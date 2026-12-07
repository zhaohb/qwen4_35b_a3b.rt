//! Speculative step policy (basalt src/spec/draft_policy.cpp idea, MIT; our own implementation): each MTP draft's
//! raw probability is calibrated online per chain depth (8 probability bins: drafts tested vs accepted), and every
//! step's total cost is measured per number of drafts (EMA, plain decode step = 0 drafts). A step drafts while
//! the expected tokens per millisecond improve and sends to verify only the drafts that pay for their row; when
//! even one draft does not pay, it runs a plain decode step. Verify is exact: the output is unchanged by the
//! choice (up to the CPU split's summation order, as before).

/// Most drafts per step the policy tracks.
pub const MAX_DRAFTS: usize = 7;
const BINS: usize = 8;
/// Prior pseudo-observations per bin (at the bin's centre times PRIOR_SCALE: raw probabilities are overconfident).
const PRIOR_N: f64 = 4.0;
const PRIOR_SCALE: f64 = 0.8;
const EMA: f64 = 0.1;
/// Steps after which a step size not chosen recently is tried once (its cost estimate may be stale).
const PROBE_EVERY: u64 = 256;

pub struct DraftPolicy {
    pub on: bool,
    /// [depth - 1][bin] = (drafts tested, accepted).
    cal: [[(f64, f64); BINS]; MAX_DRAFTS],
    /// Step cost (ms) per number of drafts sent to verify (0 = plain decode step); priors from int4 / FP8 runs.
    cost: [f64; MAX_DRAFTS + 1],
    /// One extra MTP draft (ms).
    t_draft: f64,
    last_used: [u64; MAX_DRAFTS + 1],
    steps: u64,
    /// Raw probabilities of the drafts of the step in flight.
    pub(crate) probs: Vec<f32>,
    pub stats_plain: u64,
    pub stats_drafts: [u64; MAX_DRAFTS + 1],
}

impl DraftPolicy {
    pub fn new() -> Self {
        let mut cal = [[(0.0, 0.0); BINS]; MAX_DRAFTS];
        for d in cal.iter_mut() {
            for (b, c) in d.iter_mut().enumerate() {
                *c = (PRIOR_N, PRIOR_N * (b as f64 + 0.5) / BINS as f64 * PRIOR_SCALE);
            }
        }
        let mut cost = [0.0; MAX_DRAFTS + 1];
        cost[0] = 44.0;
        for (m, c) in cost.iter_mut().enumerate().skip(1) {
            *c = 51.0 + 7.5 * (m - 1) as f64;
        }
        DraftPolicy {
            on: std::env::var("Q4_MTP_POLICY").map_or(true, |v| v != "0"),
            cal,
            cost,
            t_draft: 2.5,
            last_used: [0; MAX_DRAFTS + 1],
            steps: 0,
            probs: vec![],
            stats_plain: 0,
            stats_drafts: [0; MAX_DRAFTS + 1],
        }
    }

    fn bin(p: f32) -> usize {
        ((p.clamp(0.0, 0.9999) * BINS as f32) as usize).min(BINS - 1)
    }

    /// Calibrated chance that the draft at `depth` (1-based) is accepted given the earlier ones were.
    pub fn chance(&self, depth: usize, p: f32) -> f64 {
        let (n, a) = self.cal[(depth - 1).min(MAX_DRAFTS - 1)][Self::bin(p)];
        a / n
    }

    /// Mean calibrated chance at `depth` over the observations (the expectation before the draft exists).
    fn mean_chance(&self, depth: usize) -> f64 {
        let (n, a) = self.cal[(depth - 1).min(MAX_DRAFTS - 1)].iter().fold((0.0, 0.0), |s, c| (s.0 + c.0, s.1 + c.1));
        a / n
    }

    /// A step size that has not run for PROBE_EVERY steps (to refresh its cost), if any, among 0 ..= k.
    pub fn probe(&self, k: usize) -> Option<usize> {
        (0..=k.min(MAX_DRAFTS)).find(|&m| self.steps.saturating_sub(self.last_used[m]) > PROBE_EVERY)
    }

    /// Whether drafting one more (depth `m + 1`) is expected to pay: (e + chain * mean) / cost[m + 1] versus
    /// e / cost[m] (e: expected tokens with m drafts, chain: chance all m are accepted).
    pub fn worth_drafting(&self, m: usize, e: f64, chain: f64) -> bool {
        m < MAX_DRAFTS && (e + chain * self.mean_chance(m + 1)) / self.cost[m + 1] > e / self.cost[m]
    }

    /// Whether the drafted (depth m + 1, calibrated chance a) goes to verify: its draft time is spent either way.
    pub fn worth_verifying(&self, m: usize, e: f64, chain: f64, a: f64) -> bool {
        (e + chain * a) / self.cost[m + 1] > e / (self.cost[m] + self.t_draft)
    }

    /// Whether a plain decode step beats verifying the first draft (calibrated chance a1).
    pub fn plain_better(&self, a1: f64) -> bool {
        1.0 / self.cost[0] > (1.0 + a1) / self.cost[1]
    }

    /// After a step with `m` drafts (0 = plain) that took `ms` in total, `accepted` of them kept.
    pub fn record(&mut self, m: usize, ms: f64, accepted: usize) {
        let m = m.min(MAX_DRAFTS);
        self.steps += 1;
        self.last_used[m] = self.steps;
        self.cost[m] += EMA * (ms - self.cost[m]);
        if m == 0 {
            self.stats_plain += 1;
        } else {
            self.stats_drafts[m] += 1;
        }
        // depth d was tested iff the d - 1 before it were accepted
        let probs = std::mem::take(&mut self.probs);
        for (i, &p) in probs.iter().enumerate().take(m) {
            if i > accepted {
                break;
            }
            let c = &mut self.cal[i.min(MAX_DRAFTS - 1)][Self::bin(p)];
            c.0 += 1.0;
            if i < accepted {
                c.1 += 1.0;
            }
        }
    }

    pub fn record_draft_time(&mut self, ms: f64) {
        self.t_draft += EMA * (ms - self.t_draft);
    }

    pub fn summary(&self) -> String {
        let cal: Vec<String> = (0..3)
            .map(|d| {
                let v: Vec<String> = self.cal[d].iter().map(|(n, a)| format!("{:.2}/{:.0}", a / n, n - PRIOR_N)).collect();
                format!("d{} [{}]", d + 1, v.join(" "))
            })
            .collect();
        let cost: Vec<String> = self.cost.iter().take(5).map(|c| format!("{c:.1}")).collect();
        format!(
            "policy: plain steps {}, drafts per step {:?}; cost ms {:?}, draft {:.1} ms; calibration (chance/tested) {}",
            self.stats_plain,
            &self.stats_drafts[1..5],
            cost,
            self.t_draft,
            cal.join("; ")
        )
    }
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::new()
    }
}
