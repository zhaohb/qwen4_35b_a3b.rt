//! Native PTL kernel binaries, compiled by build.rs.
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// ocloc/IGC driver version the binaries were built with.
pub const OCLOC_VERSION: &str = env!("Q4_OCLOC_VERSION");
