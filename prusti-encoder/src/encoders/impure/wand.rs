use pcg::{borrow_pcg::state::BorrowsState, coupling::PcgCoupledEdgeKind, pcg::PcgNode};
use task_encoder::TaskEncoder;

use pcg::utils::display::DisplayWithCtxt;

use crate::encoders::{
    EncodeResult, ImpureEncVisitor,
    indirect_permission_ir::{
        ir::{one_of as ipir_one_of, place_entry as ipir_place_entry},
        record::{Op as IpirOp, Sides as IpirSides},
    },
    mir_impure::{Footprint, local_node},
};

use super::r#loop::WandOldOuter;

/// The inputs of a coupled edge with the resources each is given back as.
type Resources<'a> = Vec<(PcgNode<'a>, Vec<vir::ExprBool<'a>>)>;

impl<'vir, 'enc, E: TaskEncoder> ImpureEncVisitor<'vir, 'enc, E> {
    pub(crate) fn pcs_handle_wand(
        &mut self,
        borrows_state: &BorrowsState<'_, 'vir>,
        package: bool,
        edge: &PcgCoupledEdgeKind<'vir>,
        label: Option<&'vir str>,
        edge_to_loop: bool,
        footprint: Option<&mut Footprint<'_, 'vir>>,
    ) -> EncodeResult<'vir, (), E> {
        // TODO: there is something in the pcs which emits spurious? opaque edge creation, skip these
        if package && !edge_to_loop {
            return Ok(());
        }
        let mut old_outer = WandOldOuter::Label(label);
        let (wand, rhs) = self.coupled_wand(edge, &mut old_outer)?;
        let sides = self.coupled_wand_sides(edge);
        if !package {
            if let Some(footprint) = footprint {
                footprint.parts.push(self.vcx.mk_wand_expr(wand));
            }
            self.stmt_ipir(self.vcx.mk_apply_stmt(wand), || {
                vec![IpirOp::Apply { wand, sides }]
            });
            return Ok(());
        }
        let WandOldOuter::Label(label) = &mut old_outer else {
            unreachable!()
        };
        let label = *label.get_or_insert_with(|| self.new_label("outer_package"));
        let proof_block = self.pcs_package_script(borrows_state, rhs, label)?;
        let stmt = self.vcx.mk_package_stmt(wand, self.vcx.alloc_slice(&proof_block));
        if let Some(recorder) = &self.ipir {
            let script = proof_block.iter().flat_map(|s| recorder.ops(s)).collect();
            self.stmt_ipir(stmt, || {
                vec![IpirOp::Package {
                    wand,
                    script,
                    sides,
                }]
            });
        } else {
            self.stmt(stmt);
        }
        Ok(())
    }

    /// The tags of the predicates of the sides of a coupled edge's wand: its
    /// outputs' on the left, its inputs' on the right.
    fn coupled_wand_sides(&self, edge: &PcgCoupledEdgeKind<'vir>) -> IpirSides {
        if self.ipir.is_none() {
            return IpirSides::default();
        }
        let ctxt = self.pcg_ctxt();
        let name = |node: PcgNode<'vir>| match node {
            PcgNode::LifetimeProjection(lp) => {
                local_node(lp).map(|lp| lp.to_short_string(ctxt))
            }
            PcgNode::Place(place) => Some(ipir_place_entry(&place.to_short_string(ctxt))),
        };
        let lhs = edge
            .outputs()
            .into_iter()
            .map(|output| output.expect_lifetime_projection().to_short_string(ctxt))
            .collect::<Vec<_>>();
        let rhs = edge
            .inputs(ctxt)
            .into_iter()
            .filter_map(|input| name(*input))
            .collect::<Vec<_>>();
        IpirSides {
            lhs: (!lhs.is_empty()).then(|| ipir_one_of(&lhs)),
            rhs: (!rhs.is_empty()).then(|| ipir_one_of(&rhs)),
        }
    }

    /// The wand of a coupled edge, and the resources each input is given
    /// back as on its right-hand side.
    pub(super) fn coupled_wand(
        &mut self,
        edge: &PcgCoupledEdgeKind<'vir>,
        old_outer: &mut WandOldOuter<'vir>,
    ) -> EncodeResult<'vir, (vir::Wand<'vir>, Resources<'vir>), E> {
        let inputs = edge.inputs(self.pcg_ctxt());
        let outputs = edge.outputs();
        let mut rhs = Vec::new();
        for i in inputs {
            let mut resources = Vec::new();
            self.encode_pcg_node(&*i, &mut resources, old_outer)?;
            rhs.push((*i, resources));
        }
        let wand_rhs = rhs
            .iter()
            .flat_map(|(_, resources)| resources.iter().copied())
            .collect::<Vec<_>>();
        let mut wand_lhs = Vec::new();
        for i in outputs {
            let i = i.expect_lifetime_projection();
            let exprs = self.encode_lifetime_projection(i, old_outer)?;
            wand_lhs.extend(exprs);
        }
        let wand = self.vcx.mk_wand(
            self.vcx.mk_conj(self.vcx.alloc_slice(&wand_lhs)),
            self.vcx.mk_conj(self.vcx.alloc_slice(&wand_rhs)),
        );
        Ok((wand, rhs))
    }
}
