// Copyright 2024 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

pub mod error;

mod add_initial_conditions;
mod adjust_acquire_lengths;
mod analysis;
mod build_ir;
mod build_preambles;
mod build_tree;
mod chunk_experiment;
mod collect_signals_and_accesses;
mod compute_grids;
mod experiment_context;
mod parameter_resolver;
mod resolve_lengths;
mod resolve_parameters;
mod resolve_ppc_steps_lengths;
mod resolve_repetition_mode;
mod schedule_info;
mod scheduled_node;
mod scheduler;
mod signal_grids;
mod signal_info;
mod timing_resolver;
mod unroll_loops;
mod utils;

pub(crate) use schedule_info::RepetitionMode;
pub(crate) use scheduled_node::Node as ScheduledNode;
pub use timing_resolver::FeedbackCalculator;

pub use crate::analysis::{check_liveness, collect_updated_pulses};
pub use crate::chunk_experiment::{ChunkedParameter, ChunkingInfo, collect_chunked_parameters};
pub use crate::experiment_context::ExperimentContext;
pub use crate::scheduler::{ScheduledExperiment, schedule_experiment};
pub use crate::signal_info::SignalInfo;
