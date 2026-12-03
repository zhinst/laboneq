// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::Context;
use laboneq_dsl::types::{ParameterUid, SweepParameter};
use laboneq_ir::ParameterLookup;
use laboneq_units::tinysample::{TinySamples, seconds_to_tinysamples, tiny_samples};

use crate::ScheduledNode;
use crate::error::{Error, Result};
use crate::parameter_resolver::ParameterResolver;
use crate::scheduled_node::{Kind, Length};
use crate::signal_grids::SignalGrids;
use crate::utils::round_to_grid;

/// Sets the length of every node whose length is a swept parameter, rounded to the node's grid.
///
/// Expects the loops over sweep parameters to be unrolled.
pub(crate) fn resolve_lengths(
    root: &mut ScheduledNode,
    parameters: &HashMap<ParameterUid, SweepParameter>,
    nt_parameters: &dyn ParameterLookup,
    grids: &SignalGrids,
) -> Result<()> {
    let resolver = ParameterResolver::new(parameters, nt_parameters);
    visit(root, &resolver, grids)
}

fn visit(
    node: &mut ScheduledNode,
    resolver: &ParameterResolver<'_>,
    grids: &SignalGrids,
) -> Result<()> {
    if let Length::Param(parameter) = node.length {
        let length = resolve_length(&node.kind, parameter, node.grid(grids), resolver)?;
        node.resolve_length(length);
    }
    if let Kind::Loop {
        parameters,
        iterations,
        ..
    } = &node.kind
    {
        let mut resolver = resolver.child_scope(parameters)?;
        assert!(
            parameters.is_empty() || node.children.len() == iterations.get() as usize,
            "expected loops over sweep parameters to be unrolled"
        );
        for (iteration, child) in node.children.iter_mut().enumerate() {
            for &parameter in parameters {
                resolver.set_iteration(parameter, iteration)?;
            }
            visit(&mut child.node, &resolver, grids)?;
        }
    } else {
        for child in node.children.iter_mut() {
            visit(&mut child.node, resolver, grids)?;
        }
    }
    Ok(())
}

fn resolve_length(
    kind: &Kind,
    parameter: ParameterUid,
    grid: TinySamples,
    resolver: &ParameterResolver<'_>,
) -> Result<TinySamples> {
    let what = match kind {
        Kind::Delay { .. } => "Delay",
        Kind::PlayPulse { .. } => "Play pulse length",
        _ => unreachable!("only pulses and delays have a swept length"),
    };
    let seconds: f64 = resolver
        .get_value(&parameter)?
        .try_into()
        .map_err(Error::new)
        .with_context(|| format!("{what} must be a real number (integer or float)."))?;
    let length = seconds_to_tinysamples(seconds.into());
    Ok(tiny_samples(round_to_grid(length.value(), grid.value())))
}
