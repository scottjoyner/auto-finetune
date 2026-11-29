# Fleet training placement — read-only qualification (2026-10-22)

This script determines whether x1-370 satisfies conservative conditions to
be considered for Qwen3-8B fine-tuning. It neither runs nor authorizes
training; even a PREFLIGHT_PASS has may_launch_training: false. Run from
xwing or another Tailnet host with trusted BatchMode SSH access:

    python3 scripts/fleet_training_placement.py --target x1-370

The remote command gathers only sysfs/proc counters, PCI and ROCm inventory,
the existing lease owner (not its secret fields), and the local read-only
GPU lease observer status. SSH requires host-key verification. It never
installs drivers, rescans PCI devices, changes power state, unmounts NAS,
restarts models, dispatches training, or clears archive/security holds.

Mandatory predicates for x1:
- Host identity x1-370, >=32 GiB available RAM, >=2 GiB free swap,
  memory PSI some <=2% and full <=1% (ten-second averages).
- ROCm sees gfx1201 and at least two AMD PCI display devices, distinguishing
  the absent R9700 from the still-working integrated Radeon 890M.
- sysfs confirms R9700 (AMD PCI 1002:7551) behind x1 root port
  0000:00:03.1 with both historical AMD OCuLink switch components
  1002:1478 and 1002:1479. A USB4-attached RTX 3090 or reconnected
  TBGAA device is not a valid substitute. Any new cable/topology requires
  separate physical qualification, not a relaxation of this identity check.
- The exclusive gfx1201 lease belongs to predictive-finetuning, and
  the append-only observer reports verified ledger AND healthy observation.
- At least 200 GiB free on the physically mounted x1 SSD. No NAS writes.

Observed x1-370, 2026-10-22: physical gfx1201 missing, observer critical,
and available swap below 2 GiB. Historical root port 00:03.1 and
both Navi switch endpoints are absent from live PCI enumeration. Training stays NO_GO regardless of apparent
free RAM. These are independent blocking conditions. October 3 inventory
reported R9700 online; October 16 and later boot records show only iGPU.
TBGAA is a disconnected USB4 peripheral; its relationship to GPU unproven.
Do not blindly authorize an enclosure or rescan PCIe.

NO_GO output now includes an additive `diagnostic` field: for a vanished host
or missing R9700 it states the required evidence/device, what was available
and the remediation (restore the host/OCuLink GPU and re-qualify). The status,
reason codes, `may_launch_training: false` and exit 78 are unchanged.

Other fleet nodes were checked for free memory and resident model servers;
none was admitted. Script supports only x1-370 R9700, not blanket permission.

If R9700 returns, verify identity and custody, inspect safe swap relief
without swapoff, and reconcile leases, source provenance and rollout gates.
Leave xwing training cron and stop-file HOLD in place until separate approval.
