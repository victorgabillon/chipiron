"""Failure facts are independent of scientific publication and recovery permission.

Controlled telemetry isolates authentication failures. The adjacent live final
accounting suite supplies the real monitor, cut, shutdown and cold-reader witness.
"""

import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import managed_sessions as managed
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    read_object,
)
from tests.environments.test_morpion_managed_sessions import (
    controlled_close,
    snapshot,
)
from tests.environments.test_morpion_managed_sessions import fresh as fresh

_FAILED = """import json,sys,time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from chipiron.environments.morpion.bootstrap import managed_sessions as m
from chipiron.environments.morpion.bootstrap import continual_operator as o
from chipiron.environments.morpion.bootstrap.bootstrap_paths import MorpionBootstrapPaths
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
p=MorpionBootstrapPaths.from_work_dir(Path(sys.argv[1]));mode=sys.argv[2]
config=load_bootstrap_config(p.bootstrap_config_path);monitor=p.work_dir/'resource_monitor'
started=time.monotonic()-3;data=load_bootstrap_run_state(p.run_state_path).metadata[m.KEY]
if mode.startswith('rounded_'):started=47.82153549485156 if mode=='rounded_down' else 15.940511831617187
link=m.begin_owned(p,config,'456',started,2)
base=data['consumed_seconds'];consumed={'exhausted':2.,'overrun':2.75}.get(mode,1.75)
reason='supervisor_deadline' if mode=='changed_reason' else 'live_checkpoint_deadline_exhausted';decisive=base+.25
decision={'reason':reason,'monotonic_s':started+decisive-base,'budget_elapsed_seconds':decisive,'worker_failures':[],'control_failure':None,'managed_session':link}
usage={'session':'456','elapsed_seconds':consumed,'reason':reason,'managed_session':link}
receipt={'reason':reason,'decision':decision,'budget_elapsed_seconds':consumed,'elapsed_seconds':consumed-base,'shutdown_confirmed':mode!='unconfirmed','admission_closed':True,'forced_group_cleanup':mode=='forced','shutdown_grace_expired':mode=='forced','supervisor_exit_code':-9 if mode=='forced' else 1,'managed_owned_groups':[],'environment_owned_processes':{},'cleanup_confirmed_monotonic_s':started+consumed-base,'managed_session':link}
if mode.startswith('rounded_'):
 cleanup=started+35940-base+.1
 consumed=base+cleanup-started
 assert (started+consumed-base<cleanup) if mode=='rounded_down' else (started+consumed-base>cleanup)
 usage['elapsed_seconds']=receipt['budget_elapsed_seconds']=consumed
 receipt['elapsed_seconds']=consumed-base
 receipt['cleanup_confirmed_monotonic_s']=cleanup
if mode=='late_cleanup':receipt['cleanup_confirmed_monotonic_s']+=.001
if mode.startswith('rounded_') or mode=='future_consumption':
 now=cleanup if mode.startswith('rounded_') else started+consumed-base-.001
 check=m._failed_accounting
 def controlled_clock(*args,**kwargs):
  original=m.time;m.time=SimpleNamespace(monotonic=lambda:now)
  try:return check(*args,**kwargs)
  finally:m.time=original
 m._failed_accounting=controlled_clock
if mode=='changed_reason':receipt['reason']=usage['reason']='supervisor_failed_during_shutdown'
if mode=='forged':receipt['budget_elapsed_seconds']+=.5
if mode=='living':receipt['environment_owned_processes']={str(m._local_identity()['pid']):m._local_identity()['start_ticks']}
for name,value in [('decision_456.json',decision),('session_456.json',receipt),('usage.json',usage)]:
 if not(mode=='missing' and name=='session_456.json'):atomic_json(monitor/name,value)
original=p.run_state_path.read_bytes();put=m._put
if mode=='interrupted':
 def interrupted(*a,**kw):raise OSError('injected endpoint interruption')
 m._put=interrupted
def failure(*a,**kw):raise RuntimeError('primary checkpoint failure')
o._run_monitored_session=failure
try:
 with ExitStack() as stack:o._run_monitored(p,Path('unused'),None,monitor,None,stack,managed_ceiling=2)
except RuntimeError as error:
 assert str(error)=='primary checkpoint failure'
 notes=getattr(error,'__notes__',[])
else:raise AssertionError('failure was hidden')
assert p.run_state_path.read_bytes()==original
record=m._record_path(p,'failed-456')
if record.exists():
 before=record.read_bytes();m.finalize_failed_session_owned(p)
 assert record.read_bytes()==before and p.run_state_path.read_bytes()==original
atomic_json(p.work_dir/'failure-test.json',{'notes':notes,'recorded':record.exists(),'consumed':consumed,'inspection_clock':max(time.monotonic(),receipt['cleanup_confirmed_monotonic_s'])})
"""


def _failure(paths: Any, mode: str) -> dict[str, Any]:
    controlled_close(paths, early=True)
    result = subprocess.run(
        [sys.executable, "-B", "-c", _FAILED, str(paths.work_dir), mode],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return read_object(paths.work_dir / "failure-test.json")


@pytest.mark.parametrize(
    "mode",
    [
        "ordinary",
        "forced",
        "exhausted",
        "overrun",
        "changed_reason",
        "rounded_down",
        "rounded_up",
    ],
)
def test_failed_accounting_preserves_credit_and_fences_recovery(
    fresh: Any, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even confirmed KILL or exhausted credit can be accounted, never resumed."""
    result = _failure(fresh, mode)
    assert result["recorded"] and result["notes"] == []
    # The synthetic cleanup may be ahead of this boot's actual uptime. Inspect
    # the completed fixture timeline, as the real accelerated-clock test does.
    monkeypatch.setattr(
        managed,
        "time",
        SimpleNamespace(monotonic=lambda: result["inspection_clock"]),
    )
    config, state = snapshot(fresh)
    original = fresh.run_state_path.read_bytes()
    summary = managed.inspect(fresh, config, state)
    assert summary["status"] == "blocked/uncertain"
    assert summary["accounting_status"] == "FAILED"
    assert summary["committed_consumed_seconds"] == 1.25
    assert summary["consumed_seconds"] == result["consumed"]
    assert managed.status_summary(fresh)["remaining_seconds"] == max(
        0, 2 - result["consumed"]
    )
    assert summary["active"] == state.metadata[managed.KEY]["active"]
    assert len(summary["sessions"]) == 1
    with pytest.raises(ValueError, match="blocked/uncertain"):
        managed.plan_additional_time(fresh, summary, 2)
    with pytest.raises(ValueError, match="no positively validated close"):
        managed.recover_close_owned(fresh, config)
    with pytest.raises(
        ValueError,
        match=r"uncertain shutdown or consumed credit|decision/cleanup linkage",
    ):
        managed.failed_live_endpoint(fresh, config, state)
    assert fresh.run_state_path.read_bytes() == original


@pytest.mark.parametrize(
    "mode",
    [
        "missing",
        "forged",
        "unconfirmed",
        "living",
        "interrupted",
        "late_cleanup",
        "future_consumption",
    ],
)
def test_failed_accounting_uncertainty_keeps_primary_failure(
    fresh: Any, mode: str
) -> None:
    """Missing/forged disposition cannot seal facts or replace the primary error."""
    result = _failure(fresh, mode)
    assert not result["recorded"]
    assert len(result["notes"]) == 1
    assert result["notes"][0].startswith("FAILED accounting was not sealed:")
    config, state = snapshot(fresh)
    summary = managed.inspect(fresh, config, state)
    assert summary["status"] == "blocked/uncertain"
    assert "accounting_status" not in summary
    assert summary["consumed_seconds"] == 1.25


@pytest.mark.parametrize("target", ["record", "native", "usage", "root"])
def test_failed_accounting_rejects_changed_evidence(fresh: Any, target: str) -> None:
    """A deterministic sidecar is trusted only while every authority link agrees."""
    _failure(fresh, "ordinary")
    path = {
        "record": managed._record_path(fresh, "failed-456"),
        "native": fresh.work_dir / "resource_monitor/session_456.json",
        "usage": fresh.work_dir / "resource_monitor/usage.json",
        "root": fresh.run_state_path,
    }[target]
    value = json.loads(path.read_text())
    if target == "record":
        value["consumed_seconds"] = 0
    else:
        value["forged"] = True
    path.write_text(json.dumps(value))
    config, state = snapshot(fresh)
    with pytest.raises(ValueError):
        managed.inspect(fresh, config, state)


def test_sealed_failure_remains_readable_after_reboot_without_recovery(
    fresh: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Historical clocks/PIDs are facts of their boot, never new-boot authority."""
    result = _failure(fresh, "forced")
    assert result["recorded"]
    config, state = snapshot(fresh)
    original = fresh.run_state_path.read_bytes()
    current = {
        **managed._local_identity(),
        "boot": "00000000-0000-0000-0000-000000000001",
    }
    monkeypatch.setattr(managed, "_local_identity", lambda: current)
    monkeypatch.setattr(managed, "time", SimpleNamespace(monotonic=lambda: 1.0))
    summary = managed.status_summary(fresh)
    assert summary["status"] == "blocked/uncertain"
    assert summary["accounting_status"] == "FAILED"
    assert summary["consumed_seconds"] == result["consumed"]
    with pytest.raises(ValueError, match="no positively validated close"):
        managed.recover_close_owned(fresh, config)
    with pytest.raises(ValueError, match=r"unclosed.*reboot"):
        managed.failed_live_endpoint(fresh, config, state)
    with pytest.raises(ValueError, match="blocked/uncertain"):
        managed.plan_additional_time(fresh, summary, 2)
    current["host"] = "different-host"
    assert "same host/PID namespace" in managed.status_summary(fresh)["error"]
    assert fresh.run_state_path.read_bytes() == original
