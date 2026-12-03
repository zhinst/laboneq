// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

//! The LabOne Q Compiler: compiles an experiment from Cap'n Proto bytes into a compiled
//! experiment, with the instrument specifics behind a [`compiler_backend::CompilerBackend`].

pub mod capnp_artifacts;
mod capnp_compiled_experiment;
pub(crate) mod capnp_deserializer;
pub mod capnp_setup_description;
mod compiled_experiment;
mod compiler;
pub mod compiler_backend;
mod error;
mod execution;
pub(crate) mod experiment;
mod experiment_processor;
mod experiment_validation;
mod preprocessor;
mod real_time_loop;
mod result_shape;
mod rt_jobs;
mod setup_processor;
mod signal_view;

pub use compiler::compile_experiment;
pub use error::CompilationError;
