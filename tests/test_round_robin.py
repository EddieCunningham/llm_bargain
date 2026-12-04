"""Tests for llm_bargain/round_robin.py.

subprocess.run is replaced by fakes of sbatch, squeue, and scancel, the pool of worker processes
hands each setting to a fake of run_negotiation.py, and the health
check of a vLLM server always succeeds, so the tests need no vLLM server and no Slurm.
"""

import concurrent.futures
import os
import runpy
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures.process import BrokenProcessPool

import pandas as pd
import pytest

import llm_bargain.item as item_module

MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"]


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
  """Run the script against a three-item catalog, with run_negotiation.py faked, and return its commands."""
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  catalog = pd.DataFrame({"split": ["test", "train", "test"]}, index=[0, 1, 2])
  monkeypatch.setattr(item_module, "get_item_dataset", lambda: catalog)
  commands = []
  fail_items = set()
  slurm = {"submitted": [], "cancelled": [], "queue": {}, "dead": set(), "kill_on_call": {}, "break_pool_on_call": None}

  def fake_slurm(command):
    if command[0] == "sbatch":
      job_id = str(1000 + len(slurm["submitted"]))
      slurm["submitted"].append(command)
      slurm["queue"][job_id] = f"RUNNING gpu{len(slurm['submitted']):03d}"
      return subprocess.CompletedProcess(command, 0, stdout=f"{job_id}\n")
    if command[0] == "squeue":
      job_id = command[command.index("--jobs") + 1]
      line = "" if job_id in slurm["dead"] else slurm["queue"][job_id]
      if command[command.index("--format") + 1] == "%T":
        line = line.split(" ")[0]
      return subprocess.CompletedProcess(command, 0, stdout=line)
    slurm["cancelled"].append(command[1])
    return subprocess.CompletedProcess(command, 0)

  def fake_subprocess_run(command, **kwargs):
    if command[0] in ("sbatch", "squeue", "scancel"):
      return fake_slurm(command)
    commands.append(command)
    # A job listed in kill_on_call dies when that many negotiations have been started.
    for job_id, n_calls in slurm["kill_on_call"].items():
      if len(commands) == n_calls:
        slurm["dead"].add(job_id)
    dead_hosts = {slurm["queue"][job_id].split(" ")[1] for job_id in slurm["dead"] if job_id in slurm["queue"]}
    urls = (command[command.index("--seller-base-url") + 1], command[command.index("--buyer-base-url") + 1])
    item = int(command[command.index("--item") + 1])
    output_dir = command[command.index("--output-dir") + 1]
    __import__("pathlib").Path(output_dir).mkdir(parents=True, exist_ok=True)
    server_down = any(f"//{host}:" in url for url in urls for host in dead_hosts)
    return subprocess.CompletedProcess(command, 1 if item in fail_items or server_down else 0)

  class InlineWorkers:
    """Stands in for the pool of worker processes and hands each setting to the fake run_negotiation.py."""

    def __init__(self, max_workers, mp_context):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *exc):
      return False

    def submit(self, fn, argv, log_path):
      future = concurrent.futures.Future()
      if slurm["break_pool_on_call"] == len(commands) + 1:
        commands.append([sys.executable, "-m", "llm_bargain.run_negotiation"] + list(argv))
        future.set_exception(BrokenProcessPool("a worker died"))
        return future
      future.set_result(subprocess.run([sys.executable, "-m", "llm_bargain.run_negotiation"] + list(argv)).returncode)
      return future

  monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
  monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", InlineWorkers)
  monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: HealthyResponse())
  monkeypatch.setattr(time, "sleep", lambda seconds: None)
  monkeypatch.delenv("VLLM_API_KEY", raising=False)

  def run(*extra, servers=True):
    argv = ["round_robin", "--server-check-seconds", "0.001"] + ([f"--server={m}=http://{m.split('/')[-1]}:8000/v1" for m in MODELS] if servers else []) + list(extra)
    monkeypatch.setattr(sys, "argv", argv)
    commands.clear()
    # runpy runs a fresh copy of the script, so a copy imported by another test must not linger.
    monkeypatch.delitem(sys.modules, "llm_bargain.round_robin", raising=False)
    runpy.run_module("llm_bargain.round_robin", run_name="__main__")
    return [dict(zip(c[3::2], c[4::2])) for c in commands]

  run.tmp_path = tmp_path
  # The commands as the script built them, for flags that take no value.
  run.commands = commands

  run.fail_items = fail_items
  run.slurm = slurm
  return run


class HealthyResponse:
  status = 200

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    return False


def test_every_pairing_plays_every_test_item_once_with_the_item_as_seed(fake_run):
  calls = fake_run("--n-parallel", "3")
  settings = sorted((c["--seller-model"], c["--buyer-model"], c["--item"]) for c in calls)
  assert settings == sorted((s, b, i) for s in MODELS for b in MODELS for i in ("0", "2"))
  # The seed depends only on the item, so every pairing sees the same reservation prices for it.
  assert all(c["--random_seed"] == c["--item"] for c in calls)
  # Each agent talks to the server of its own model.
  assert all(c["--seller-base-url"] == f"http://{c['--seller-model'].split('/')[-1]}:8000/v1" for c in calls)
  assert all(c["--buyer-base-url"] == f"http://{c['--buyer-model'].split('/')[-1]}:8000/v1" for c in calls)


def test_the_status_line_setting_reaches_every_negotiation(fake_run):
  # run_negotiation.py reads the setting from its own command line, so each command has to carry it.
  assert len(fake_run()) == 8
  assert all("--status-text" in c and "--no-status-text" not in c for c in fake_run.commands)
  for path in fake_run.tmp_path.rglob("DONE"):
    path.unlink()
  assert len(fake_run("--no-status-text")) == 8
  assert all("--no-status-text" in c and "--status-text" not in c for c in fake_run.commands)


def test_shards_split_the_settings_without_overlap(fake_run):
  shards = [fake_run("--shard", str(k), "--n-shards", "3") for k in range(3)]
  settings = [(c["--seller-model"], c["--buyer-model"], c["--item"]) for shard in shards for c in shard]
  assert len(settings) == len(set(settings)) == 8


def test_a_second_run_retries_only_the_settings_that_failed(fake_run):
  fake_run.fail_items.add(2)
  first = fake_run()
  assert len(first) == 8
  fake_run.fail_items.clear()
  second = fake_run()
  assert sorted((c["--seller-model"], c["--buyer-model"]) for c in second) == sorted((s, b) for s in MODELS for b in MODELS)
  assert all(c["--item"] == "2" for c in second)
  assert fake_run() == []


def test_limit_runs_only_that_many_settings(fake_run):
  assert len(fake_run("--limit", "3")) == 3


def test_model_flags_start_one_server_each_and_cancel_them_at_the_end(fake_run):
  calls = fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", servers=False)

  submitted = fake_run.slurm["submitted"]
  assert [c[c.index("--constraint") + 1] for c in submitted] == ["a16", "a40"]
  # Two servers can share a node, so each serves on its own port.
  assert [c[-1].split("--port ")[1].split()[0] for c in submitted] == ["8000", "8001"]
  assert {c["--seller-base-url"] for c in calls} == {"http://gpu001:8000/v1", "http://gpu002:8001/v1"}
  assert sorted(fake_run.slurm["cancelled"]) == ["1000", "1001"]
  # The servers and the negotiations share a key that this run made up.
  assert len(os.environ["VLLM_API_KEY"]) == 32


def test_servers_are_cancelled_when_one_dies_before_serving(fake_run):
  # The second job leaves the queue without ever running, as a job that fails at startup does.
  fake_run.slurm["dead"].add("1001")
  with pytest.raises(RuntimeError, match="1001"):
    fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", servers=False)
  assert sorted(fake_run.slurm["cancelled"]) == ["1000", "1001"]


def test_a_server_that_reaches_its_time_limit_while_another_restarts_is_replaced_too(fake_run, monkeypatch):
  # The first server dies when the third negotiation starts, which ends round 1. While round 2 waits
  # for its replacement (job 1002 on gpu003), the second server, which served in round 1, reaches its
  # time limit.
  fake_run.slurm["kill_on_call"]["1000"] = 3

  def health_check(url, timeout):
    if "gpu003" in url:
      fake_run.slurm["dead"].add("1001")
    return HealthyResponse()
  monkeypatch.setattr(urllib.request, "urlopen", health_check)

  fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", "--n-parallel", "1", servers=False)

  # Both lost servers are replaced, and every setting finishes.
  assert len(fake_run.slurm["submitted"]) == 4
  assert len(list(fake_run.tmp_path.glob("runs/round_robin/*/*/DONE"))) == 8

def test_a_server_lost_partway_is_restarted_and_every_setting_finishes(fake_run):
  # The first server dies when the third negotiation starts, as a preempted job would.
  fake_run.slurm["kill_on_call"]["1000"] = 3
  fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", "--n-parallel", "1", servers=False)

  # One replacement job for the lost server, and every job is cancelled at the end.
  assert len(fake_run.slurm["submitted"]) == 3
  assert sorted(fake_run.slurm["cancelled"]) == ["1000", "1001", "1002"]
  done = list(fake_run.tmp_path.glob("runs/round_robin/*/*/DONE"))
  assert len(done) == 8



def test_sigterm_cancels_the_vllm_jobs_before_the_running_settings_finish(fake_run, monkeypatch):
  # Slurm kills the controller shortly after SIGTERM, before the settings in flight can drain, so the
  # handler itself must release the GPUs.
  import signal
  handlers = {}
  monkeypatch.setattr(signal, "signal", lambda signum, handler: handlers.__setitem__(signum, handler))
  cancelled_at_signal = []

  fake_negotiation = subprocess.run
  def negotiation_interrupted_by_sigterm(command, **kwargs):
    result = fake_negotiation(command, **kwargs)
    if command[0] not in ("sbatch", "squeue", "scancel") and not cancelled_at_signal:
      with pytest.raises(SystemExit):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
      cancelled_at_signal.append(sorted(fake_run.slurm["cancelled"]))
    return result
  monkeypatch.setattr(subprocess, "run", negotiation_interrupted_by_sigterm)

  fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", "--n-parallel", "1", "--limit", "2", servers=False)
  assert cancelled_at_signal == [["1000", "1001"]]


def test_a_dead_worker_ends_the_round_and_the_next_round_finishes_every_setting(fake_run):
  # The worker running the third setting dies outside Python, which breaks the whole pool.
  fake_run.slurm["break_pool_on_call"] = 3
  fake_run("--model", f"{MODELS[0]}=a16", "--model", f"{MODELS[1]}=a40", "--n-parallel", "1", servers=False)

  # The servers were fine, so none is replaced, and the second round runs what the first left undone.
  assert len(fake_run.slurm["submitted"]) == 2
  done = list(fake_run.tmp_path.glob("runs/round_robin/*/*/DONE"))
  assert len(done) == 8


def test_a_worker_logs_the_setting_and_reports_failure_as_exit_code_1(monkeypatch, tmp_path):
  import llm_bargain.run_negotiation as run_negotiation
  round_robin = load_round_robin_module()

  def fake_main(argv):
    print(f"negotiating {argv}")
    if "--fail" in argv:
      raise RuntimeError("server went away")

  monkeypatch.setattr(run_negotiation, "main", fake_main)
  assert round_robin.run_negotiation_in_worker(["--item", "3"], tmp_path / "ok.log") == 0
  assert round_robin.run_negotiation_in_worker(["--fail"], tmp_path / "bad.log") == 1
  assert "negotiating ['--item', '3']" in (tmp_path / "ok.log").read_text()
  # A failed setting's log holds the traceback, so the reason is there to read.
  assert "RuntimeError: server went away" in (tmp_path / "bad.log").read_text()

METRICS_TEXT = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0",model_name="m"}} {running}
vllm:num_requests_waiting{{engine="0",model_name="m"}} {waiting}
vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {kv}
vllm:generation_tokens_total{{engine="0",model_name="m"}} {generated}
vllm:prompt_tokens_total{{engine="0",model_name="m"}} {prompt}
vllm:prefix_cache_queries_total{{engine="0",model_name="m"}} {prompt}
vllm:prefix_cache_hits_total{{engine="0",model_name="m"}} {hits}
vllm:num_preemptions_total{{engine="0",model_name="m"}} {preemptions}
vllm:request_success_total{{engine="0",finished_reason="stop",model_name="m"}} 3.0
"""


def load_round_robin_module():
  import importlib
  return importlib.import_module("llm_bargain.round_robin")


def test_read_vllm_metrics_sums_each_metric_over_its_labels():
  module = load_round_robin_module()
  text = METRICS_TEXT.format(running=30, waiting=2, kv=0.9, generated=1000, prompt=5000, hits=4000, preemptions=1)
  text += 'vllm:num_requests_running{engine="1",model_name="m"} 5\n'
  metrics = module.parse_vllm_metrics(text)
  assert metrics["vllm:num_requests_running"] == 35
  assert metrics["vllm:kv_cache_usage_perc"] == 0.9
  assert metrics["vllm:prefix_cache_hits_total"] == 4000


def test_metrics_row_turns_counters_into_rates_over_the_interval():
  module = load_round_robin_module()
  before = module.parse_vllm_metrics(METRICS_TEXT.format(running=30, waiting=0, kv=0.8, generated=1000, prompt=5000, hits=4000, preemptions=1))
  after = module.parse_vllm_metrics(METRICS_TEXT.format(running=36, waiting=4, kv=0.95, generated=5000, prompt=7000, hits=5500, preemptions=3))
  row = module.metrics_row(before, after, seconds=10.0)
  assert row["running"] == 36 and row["waiting"] == 4
  assert row["kv_cache_usage"] == 0.95
  assert row["generation_tokens_per_s"] == 400.0
  # 2000 prompt tokens arrived, 1500 came from the prefix cache, and the other 500 were computed.
  assert row["prefill_tokens_per_s"] == 50.0
  assert row["prefix_cache_hit_rate"] == 0.75
  assert row["preemptions"] == 2


def test_metrics_are_recorded_per_server_while_settings_run(fake_run, monkeypatch):
  readings = {"count": 0}

  class MetricsResponse(HealthyResponse):
    def read(self):
      readings["count"] += 1
      n = readings["count"]
      return METRICS_TEXT.format(running=20, waiting=0, kv=0.5, generated=100*n, prompt=1000*n, hits=800*n, preemptions=0).encode()

  monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: MetricsResponse() if url.endswith("/metrics") else HealthyResponse())

  # Each fake negotiation takes a moment, so the logger reads every server several times during the run.
  fake_negotiation = subprocess.run
  def slow_negotiation(command, **kwargs):
    if command[0] not in ("sbatch", "squeue", "scancel"):
      threading.Event().wait(0.05)
    return fake_negotiation(command, **kwargs)
  monkeypatch.setattr(subprocess, "run", slow_negotiation)

  fake_run("--metrics-seconds", "0.01", "--n-parallel", "1")

  rows = (fake_run.tmp_path / "runs" / "round_robin" / "vllm_metrics.csv").read_text().splitlines()
  assert rows[0].startswith("time,model,running,waiting,kv_cache_usage")
  assert {row.split(",")[1] for row in rows[1:]} == set(MODELS)


def test_a_gpu_count_splits_the_model_over_that_many_gpus_of_one_job(fake_run):
  fake_run("--model", f"{MODELS[0]}=rtx8000", "--model", f"{MODELS[1]}=a16:2", servers=False)
  single, split = fake_run.slurm["submitted"]
  # A GPU name that contains an x or digits is still one GPU.
  assert (single[single.index("--gpus") + 1], single[single.index("--constraint") + 1]) == ("1", "rtx8000")
  assert (split[split.index("--gpus") + 1], split[split.index("--constraint") + 1]) == ("2", "a16")
  assert "--tensor-parallel-size 2" in split[-1] and "--tensor-parallel-size" not in single[-1]
  # Unity refuses a job with several GPUs unless it names its node count, and tensor parallelism needs one node.
  assert split[split.index("--nodes") + 1] == "1"
