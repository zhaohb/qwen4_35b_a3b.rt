//! Raw Level Zero bindings. All `unsafe` use is wrapped by the `ze` crate.
#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code, clippy::all)]
include!(concat!(env!("OUT_DIR"), "/ze.rs"));
