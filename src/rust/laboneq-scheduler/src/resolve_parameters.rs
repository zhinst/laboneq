// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::Context;
use laboneq_dsl::operation::OpaqueOrValue;
use laboneq_dsl::types::ValueOrParameter;
use laboneq_ir::IrKind;

use crate::error::{Error, Result};
use crate::parameter_resolver::ParameterResolver;

/// Replaces the parameters in the fields of `kind` with their values.
pub(crate) fn resolve_parameter_fields(
    kind: &mut IrKind,
    resolver: &ParameterResolver<'_>,
) -> Result<()> {
    match kind {
        IrKind::SetOscillatorFrequency(obj) => {
            for (_, value) in &mut obj.values {
                if let ValueOrParameter::Parameter(param_uid) = value {
                    *value = ValueOrParameter::Value(
                        resolver
                            .get_value(param_uid)?
                            .try_into()
                            .map_err(Error::new)
                            .with_context(
                                || "Oscillator frequency must be a real number (integer or float).",
                            )?,
                    );
                }
            }
        }
        IrKind::PpcStep(obj) => {
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.pump_power {
                obj.pump_power = Some(ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "PPC pump power must be a real number (integer or float).",
                        )?,
                ));
            }
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.pump_frequency {
                obj.pump_frequency = Some(ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "PPC pump frequency must be a real number (integer or float).",
                        )?,
                ));
            }
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.probe_power {
                obj.probe_power = Some(ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "PPC probe power must be a real number (integer or float).",
                        )?,
                ));
            }
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.probe_frequency {
                obj.probe_frequency = Some(ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "PPC probe frequency must be a real number (integer or float).",
                        )?,
                ));
            }
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.cancellation_phase {
                obj.cancellation_phase = Some(ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "PPC cancellation phase must be a real number (integer or float).",
                        )?,
                ));
            }
            if let Some(ValueOrParameter::Parameter(param_uid)) = &obj.cancellation_attenuation {
                obj.cancellation_attenuation = Some(ValueOrParameter::Value(
                    resolver.get_value(param_uid)?.try_into().map_err(Error::new).with_context(
                        || "PPC cancellation attenuation must be a real number (integer or float).",
                    )?,
                ));
            }
        }
        IrKind::Acquire(obj) => {
            for value in obj
                .pulse_parameters
                .iter_mut()
                .chain(&mut obj.parameters)
                .flat_map(HashMap::values_mut)
            {
                resolve_pulse_parameter(value, resolver)?;
            }
        }
        IrKind::PlayPulse(obj) => {
            if let ValueOrParameter::Parameter(param_uid) = &obj.amplitude {
                obj.amplitude = ValueOrParameter::ResolvedParameter {
                    value: resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(|| "Pulse amplitude must be complex or float value.")?,
                    uid: *param_uid,
                };
            }
            if let Some(phase) = obj.phase.as_mut()
                && let ValueOrParameter::Parameter(param_uid) = phase
            {
                *phase = ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(|| "Pulse phase must be a numeric value.")?,
                );
            }
            if let Some(increment) = obj.increment_oscillator_phase.as_mut()
                && let ValueOrParameter::Parameter(param_uid) = increment
            {
                *increment = ValueOrParameter::ResolvedParameter {
                    value: resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "Pulse increment oscillator phase must be a numeric value.",
                        )?,
                    uid: *param_uid,
                };
            }
            if let Some(set_phase) = obj.set_oscillator_phase.as_mut()
                && let ValueOrParameter::Parameter(param_uid) = set_phase
            {
                *set_phase = ValueOrParameter::Value(
                    resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(|| "Pulse set oscillator phase must be a numeric value.")?,
                );
            }
            for value in obj
                .pulse_parameters
                .values_mut()
                .chain(obj.parameters.values_mut())
            {
                resolve_pulse_parameter(value, resolver)?;
            }
        }
        IrKind::ChangeOscillatorPhase(obj) => {
            if let Some(increment) = obj.increment.as_mut()
                && let ValueOrParameter::Parameter(param_uid) = increment
            {
                *increment = ValueOrParameter::ResolvedParameter {
                    value: resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "Change oscillator phase increment must be a numeric value.",
                        )?,
                    uid: *param_uid,
                };
            }
            if let Some(set_phase) = obj.set.as_mut()
                && let ValueOrParameter::Parameter(param_uid) = set_phase
            {
                *set_phase = ValueOrParameter::ResolvedParameter {
                    value: resolver
                        .get_value(param_uid)?
                        .try_into()
                        .map_err(Error::new)
                        .with_context(
                            || "Change oscillator phase set value must be a numeric value.",
                        )?,
                    uid: *param_uid,
                };
            }
        }
        _ => {}
    }
    Ok(())
}

fn resolve_pulse_parameter(value: &mut OpaqueOrValue, resolver: &ParameterResolver) -> Result<()> {
    if let OpaqueOrValue::ValueOrParameter(ValueOrParameter::Parameter(uid)) = value {
        *value = OpaqueOrValue::ValueOrParameter(ValueOrParameter::Value(resolver.get_value(uid)?));
    }
    Ok(())
}
