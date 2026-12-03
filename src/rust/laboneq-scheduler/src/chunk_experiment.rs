// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;

use laboneq_dsl::ExperimentNode;
use laboneq_dsl::operation::Operation;
use laboneq_dsl::types::{ParameterUid, SweepParameter};

use crate::error::{Error, Result};

/// Information about chunking of experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkingInfo<'a> {
    /// Current chunking index (0-based).
    pub index: usize,
    /// Total number of chunks.
    pub count: NonZeroU32,
    /// The parameters of the chunked sweeps.
    pub parameters: &'a [ChunkedParameter],
}

impl ChunkingInfo<'_> {
    fn current_chunk_range(&self, total_iterations: NonZeroU32) -> std::ops::Range<usize> {
        let chunk_size = total_iterations.get() / self.count;
        let start = self.index * chunk_size as usize;
        let end = ((self.index + 1) * chunk_size as usize).min(total_iterations.get() as usize);
        start..end
    }
}

/// A parameter of a chunked sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkedParameter {
    pub uid: ParameterUid,
    /// The iteration count of the sweep, before chunking.
    pub sweep_len: NonZeroU32,
}

/// Returns the parameters of the chunked sweeps below `root`.
///
/// Fails when a parameter is used in more than one sweep.
pub fn collect_chunked_parameters(root: &ExperimentNode) -> Result<Vec<ChunkedParameter>> {
    let mut chunked = Vec::new();
    collect_chunked_parameters_impl(root, &mut chunked, &mut HashSet::new())?;
    Ok(chunked)
}

fn collect_chunked_parameters_impl(
    node: &ExperimentNode,
    chunked: &mut Vec<ChunkedParameter>,
    sweep_bound_parameters: &mut HashSet<ParameterUid>,
) -> Result<()> {
    if let Operation::Sweep(obj) = &node.kind {
        for param in obj.parameters.iter() {
            // TODO: Currently parameters used in a chunked sweep cannot be used in any other sweeps
            if !sweep_bound_parameters.insert(*param) {
                let msg = format!(
                    "Parameters used in a chunked sweep cannot be used in multiple sweeps: '{}'",
                    param.0
                );
                return Err(Error::new(msg));
            }
        }
        if obj.is_chunked() {
            chunked.extend(obj.parameters.iter().map(|param| ChunkedParameter {
                uid: *param,
                sweep_len: obj.count,
            }));
        }
    }
    for child in node.children.iter() {
        collect_chunked_parameters_impl(child, chunked, sweep_bound_parameters)?;
    }
    Ok(())
}

/// Restricts the chunked sweep parameters to the current chunk.
///
/// TODO: In future consider chunking the sweep itself directly, instead of
/// working around it like this. Will perhaps need a refactor.
pub(crate) fn slice_chunked_parameters(
    parameters: &mut HashMap<ParameterUid, SweepParameter>,
    chunking_info: &ChunkingInfo,
) {
    for chunked in chunking_info.parameters {
        let old_param = parameters.get(&chunked.uid).unwrap();
        let new_param = old_param.slice(chunking_info.current_chunk_range(chunked.sweep_len));
        parameters.insert(chunked.uid, new_param);
    }
}

#[cfg(test)]
mod tests {
    use super::{ChunkingInfo, collect_chunked_parameters, slice_chunked_parameters};
    use laboneq_common::named_id::NamedId;
    use laboneq_dsl::node_structure;
    use laboneq_dsl::operation::Operation;
    use laboneq_dsl::operation::builders::SweepBuilder;
    use laboneq_dsl::types::{ParameterUid, SectionUid, SweepParameter};
    use numeric_array::NumericArray;
    use std::collections::HashMap;
    use std::vec;

    #[test]
    fn test_slice_chunked_parameters_first_chunk() {
        let parameter0 =
            SweepParameter::new(ParameterUid(NamedId::debug_id(1)), Vec::from_iter(0..12)).unwrap();
        let target_loop_uid = SectionUid(NamedId::debug_id(1));
        let chunked_sweep = SweepBuilder::new(
            target_loop_uid,
            vec![parameter0.uid],
            (parameter0.len() as u32).try_into().unwrap(),
        )
        .chunk_count(3.try_into().unwrap())
        .build();
        let root = node_structure!(Operation::Root, [(Operation::Sweep(chunked_sweep), [])]);

        let mut parameters = HashMap::from_iter([(parameter0.uid, parameter0.clone())]);
        let chunked = collect_chunked_parameters(&root).unwrap();
        slice_chunked_parameters(
            &mut parameters,
            &ChunkingInfo {
                index: 0,
                count: 3.try_into().unwrap(),
                parameters: &chunked,
            },
        );

        // Test that the new parameter has the expected values
        assert_eq!(parameters.len(), 1);
        assert_eq!(
            parameters[&parameter0.uid].values,
            NumericArray::Integer64(vec![0, 1, 2, 3]).into()
        );
        // The sliced length is what building the tree uses as the loop's iteration count.
        assert_eq!(parameters[&parameter0.uid].len(), 4);

        // The experiment tree is left untouched; only the parameters are sliced.
        let chunked_sweep_expected = SweepBuilder::new(
            target_loop_uid,
            vec![parameter0.uid],
            12.try_into().unwrap(),
        )
        .chunk_count(3.try_into().unwrap())
        .build();

        let root_expected = node_structure!(
            Operation::Root,
            [(Operation::Sweep(chunked_sweep_expected), [])]
        );
        assert_eq!(root, root_expected);
    }

    #[test]
    fn test_slice_chunked_parameters_last_chunk() {
        let parameter0 =
            SweepParameter::new(ParameterUid(NamedId::debug_id(1)), Vec::from_iter(0..12)).unwrap();
        let target_loop_uid = SectionUid(NamedId::debug_id(1));
        let chunked_sweep = SweepBuilder::new(
            target_loop_uid,
            vec![parameter0.uid],
            (parameter0.len() as u32).try_into().unwrap(),
        )
        .chunk_count(3.try_into().unwrap())
        .build();

        // Source experiment
        let root = node_structure!(Operation::Root, [(Operation::Sweep(chunked_sweep), [])]);

        let mut parameters = HashMap::from_iter([(parameter0.uid, parameter0.clone())]);

        let chunked = collect_chunked_parameters(&root).unwrap();
        slice_chunked_parameters(
            &mut parameters,
            &ChunkingInfo {
                index: 2,
                count: 3.try_into().unwrap(),
                parameters: &chunked,
            },
        );

        // Test that the new parameter has the expected values
        assert_eq!(parameters.len(), 1);
        assert_eq!(
            parameters[&parameter0.uid].values,
            NumericArray::Integer64(vec![8, 9, 10, 11]).into()
        );
        // The sliced length is what building the tree uses as the loop's iteration count.
        assert_eq!(parameters[&parameter0.uid].len(), 4);

        // The experiment tree is left untouched; only the parameters are sliced.
        let chunked_sweep_expected = SweepBuilder::new(
            target_loop_uid,
            vec![parameter0.uid],
            12.try_into().unwrap(),
        )
        .chunk_count(3.try_into().unwrap())
        .build();

        let root_expected = node_structure!(
            Operation::Root,
            [(Operation::Sweep(chunked_sweep_expected), [])]
        );
        assert_eq!(root, root_expected);
    }
}
