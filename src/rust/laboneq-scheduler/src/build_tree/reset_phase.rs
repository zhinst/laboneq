// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use laboneq_dsl::types::{OscillatorKind, SectionUid};
use laboneq_log::diagnostic;
use laboneq_units::tinysample::{
    TinySamples, seconds_to_tinysamples, tiny_samples, tinysamples_to_seconds,
};
use num_traits::Inv;

use crate::error::Result;
use crate::experiment_context::ExperimentContext;
use crate::scheduled_node::{Kind, Length, Source};
use crate::utils::{ceil_to_grid, lcm};
use crate::{ScheduledNode, SignalInfo};

/// Creates a [ScheduledNode] that represents a [IrKind::ResetOscillatorPhase] for the given signals.
///
/// `length` and `grid` follow from the `oscillator_reset_duration` and
/// `lo_frequency_granularity` of the hardware modulated signals.
pub(crate) fn handle_reset_oscillator_phase<T: SignalInfo>(
    signals: &[&T],
    ctx: &ExperimentContext<T>,
    system_grid: TinySamples,
    section_uid: SectionUid,
) -> Result<ScheduledNode<'static>> {
    let (grid, length) = grid_and_length(signals, ctx, system_grid, section_uid)?;
    let kind = Kind::ResetOscillatorPhase {
        signals: signals.iter().map(|s| s.uid()).collect(),
        grid,
    };
    Ok(ScheduledNode::childless(
        kind,
        Source::None,
        Length::Known(length),
    ))
}

/// Returns the grid and the length of a phase reset of `signals`.
fn grid_and_length<T: SignalInfo>(
    signals: &[&T],
    ctx: &ExperimentContext<T>,
    system_grid: TinySamples,
    section_uid: SectionUid,
) -> Result<(TinySamples, TinySamples)> {
    let mut hw_reset_signals = Vec::new();
    for signal in signals {
        if let Some(osc) = signal.oscillator()
            && osc.kind == OscillatorKind::Hardware
        {
            hw_reset_signals.push(signal);
        }
    }
    let mut grid = 1;
    let mut length = 0;
    for signal in hw_reset_signals.iter() {
        let duration = seconds_to_tinysamples(signal.oscillator_reset_duration());
        length = length.max(duration.value());
        grid = lcm(grid, system_grid.value());
        if let Some(lo_freq_granularity) = signal.lo_frequency_granularity() {
            // Align the grid to the LO granularity, so the phase is consistent after the NCO reset.
            let duration = seconds_to_tinysamples(lo_freq_granularity.inv());
            let grid_adjusted = lcm(grid, duration.value());
            // TODO: Returns a dedicated result type with logging information instead of logging directly here?
            if grid != grid_adjusted {
                let section_label = ctx
                    .id_store
                    .resolve(section_uid)
                    .unwrap_or("unnamed section");
                diagnostic!(
                    "Phase reset in section '{}' has extended the section's timing grid to {}, so to be commensurate with the local oscillator.",
                    section_label,
                    tinysamples_to_seconds(tiny_samples(grid_adjusted)),
                );
            }
            grid = grid_adjusted;
        }
        diagnostic!(
            "An additional delay of {} has been added on signal '{}' to wait for the phase reset.",
            signal.oscillator_reset_duration(),
            ctx.resolve_uid(signal.uid())?,
        );
    }
    Ok((tiny_samples(grid), tiny_samples(ceil_to_grid(length, grid))))
}
