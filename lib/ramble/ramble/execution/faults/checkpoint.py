# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Built-in `checkpoint_resume` modifier builder (ADR-10, RFC 003 Section 4.6)."""

from __future__ import annotations

from typing import Literal

from ramble.env.types import CommandSpec, EnvVarOp
from ramble.execution.builder import ExecutionPlanBuilder
from ramble.execution.plan import (
    AllocationSetupStep,
    EpilogueStep,
    RankWrapperSpec,
    ResourceClaim,
    SignalConfig,
)
from ramble.ir import CheckpointContractIR


def _normalize_signal_literal(sig: str) -> Literal["USR1", "USR2", "TERM"]:
    cleaned = sig.upper().removeprefix("SIG")
    if cleaned in ("USR1", "USR2", "TERM"):
        return cleaned  # type: ignore[return-value]
    return "USR1"


def _normalize_app_signal(sig: str) -> Literal["USR1", "TERM", "INT"]:
    cleaned = sig.upper().removeprefix("SIG")
    if cleaned in ("USR1", "TERM", "INT"):
        return cleaned  # type: ignore[return-value]
    return "USR1"


class CheckpointResumeModifierBuilder:
    """Applies the portable `checkpoint_resume` modifier contract onto `ExecutionPlanBuilder`."""

    OWNER = "checkpoint_resume"

    def __init__(
        self,
        *,
        contract: CheckpointContractIR | None = None,
        checkpoint_dir: str,
        latest_checkpoint: str = "",
        signal_file: str = "/tmp/ramble.signal",
        epilogue_reserve_sec: int = 45,
        runtime_pyz: str = "${RAMBLE_RUNTIME_PYZ}",
    ) -> None:
        self.contract = contract or CheckpointContractIR()
        self.checkpoint_dir = checkpoint_dir
        self.latest_checkpoint = latest_checkpoint
        self.signal_file = signal_file
        self.epilogue_reserve_sec = epilogue_reserve_sec
        self.runtime_pyz = runtime_pyz

    def build_env_ops(
        self,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int,
    ) -> tuple[EnvVarOp, ...]:
        """Build all 9 canonical `checkpoint_resume` contract environment variables."""
        is_resume = "1" if self.latest_checkpoint else "0"
        manifest_path = f"{self.checkpoint_dir}/.ramble_checkpoints.json"
        return (
            EnvVarOp(
                name="RAMBLE_CAMPAIGN_ID",
                op="set",
                value=campaign_id,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_RUN_ID",
                op="set",
                value=run_id,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name=self.contract.attempt_var,
                op="set",
                value=str(attempt),
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_IS_RESUME",
                op="set",
                value=is_resume,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name=self.contract.checkpoint_dir_var,
                op="set",
                value=self.checkpoint_dir,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_LATEST_CHECKPOINT",
                op="set",
                value=self.latest_checkpoint,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_CHECKPOINT_MANIFEST",
                op="set",
                value=manifest_path,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_SIGNAL_LEAD_TIME_SEC",
                op="set",
                value=str(self.contract.grace_period_sec),
                stage="runtime",
                owner_layer=self.OWNER,
            ),
            EnvVarOp(
                name="RAMBLE_SIGNAL_FILE",
                op="set",
                value=self.signal_file,
                stage="runtime",
                owner_layer=self.OWNER,
            ),
        )

    def apply(
        self,
        builder: ExecutionPlanBuilder,
        *,
        campaign_id: str,
        run_id: str,
        attempt: int,
    ) -> ExecutionPlanBuilder:
        """Apply `checkpoint_resume` scopes, signal forwarding, claim, and capability."""
        env_ops = self.build_env_ops(campaign_id=campaign_id, run_id=run_id, attempt=attempt)
        sig_cfg = SignalConfig(
            pre_walltime_signal=_normalize_signal_literal(self.contract.preempt_signal),
            lead_time_sec=self.contract.grace_period_sec,
            epilogue_reserve_sec=min(
                self.epilogue_reserve_sec,
                max(0, self.contract.grace_period_sec - 1),
            ),
            app_forward_signal=_normalize_app_signal(self.contract.preempt_signal),
        )
        builder.set_signal_config(sig_cfg)

        # Exclusive signal_usr1_handler claim & posix_signals capability
        builder.add_claim(
            ResourceClaim(
                claim_key="signal_usr1_handler",
                owner=self.OWNER,
                mode="exclusive",
                rank_scope="all",
                reason="checkpoint_resume manages pre-walltime SIGUSR1 forwarding.",
            )
        )
        builder.require_capability("posix_signals")

        # Scope 1: resolve verified committed checkpoints before workload launches
        builder.add_allocation_setup(
            AllocationSetupStep(
                step_id="checkpoint_resolve",
                owner=self.OWNER,
                priority=15,
                command=CommandSpec(
                    argv=(
                        "python3",
                        self.runtime_pyz,
                        "resolve-checkpoint",
                        "--checkpoint-dir",
                        self.checkpoint_dir,
                    )
                ),
                run_on="head_node",
                timeout_sec=30,
            )
        )

        # Scope 4: priority 25 rank_wrapper exporting the 9 checkpoint/signal variables
        builder.add_rank_wrapper(
            RankWrapperSpec(
                wrapper_id="checkpoint_resume",
                owner=self.OWNER,
                priority=25,
                mode="env_inject",
                env=env_ops,
            )
        )

        # Scope 5: register committed checkpoints in guaranteed epilogue
        builder.add_epilogue(
            EpilogueStep(
                step_id="register_checkpoints",
                owner=self.OWNER,
                priority=30,
                command=CommandSpec(
                    argv=(
                        "python3",
                        self.runtime_pyz,
                        "register-artifacts",
                        "--checkpoint-dir",
                        self.checkpoint_dir,
                    )
                ),
                run_on="head_node",
                run_condition="always",
                timeout_sec=30,
                best_effort=True,
            )
        )
        return builder
