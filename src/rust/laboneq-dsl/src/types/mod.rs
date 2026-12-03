// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

mod acquisition_type;
mod amplifier_pump;
mod averaging_mode;
mod complex_or_float;
mod marker;
mod match_target;
mod numeric_literal;
mod opaque_value;
mod oscillator;
mod pulse_def;
mod quantity;
mod repetition_mode;
mod section_alignment;
mod section_timing_mode;
mod sweep_parameter;
mod trigger;
mod value_or_parameter;

pub use acquisition_type::*;
pub use amplifier_pump::*;
pub use averaging_mode::AveragingMode;
pub use complex_or_float::*;
pub use marker::*;
pub use match_target::MatchTarget;
pub use numeric_literal::*;
pub use opaque_value::{OpaquePayload, OpaqueValue, OpaqueValueInterner};
pub use oscillator::*;
pub use pulse_def::*;
pub use quantity::*;
pub use repetition_mode::RepetitionMode;
pub use section_alignment::SectionAlignment;
pub use section_timing_mode::SectionTimingMode;
pub use sweep_parameter::*;
pub use trigger::Trigger;
pub use value_or_parameter::*;

pub use laboneq_common::near_time::FixedValueOrParameter;

pub type UserRegister = u16;

#[doc(inline)]
pub use laboneq_common::uid::*;
