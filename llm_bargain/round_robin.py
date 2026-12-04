"""
Run the round robin. Every seller model plays every buyer model on every item of one split, and each
(seller, buyer, item) setting is one call to the main function of run_negotiation.py.

Each model needs a vLLM server. --model MODEL=GPU_TYPE has the script submit a Slurm job that serves
the model on one GPU of that type, wait until the server answers, and cancel the job when the round robin
ends. --server MODEL=URL uses a server that is already running instead. --n-parallel worker processes
run the settings, one setting at a time each. A worker imports run_negotiation.py and loads the item
dataset and the tokenizers once, then runs setting after setting, so a setting spends its time on the
servers rather than on starting Python. A setting whose output folder holds a DONE file is skipped, so a
run that dies partway can be started again with the same command.

A vLLM job can end before the round robin does, through preemption or its time limit. The script
checks the servers while settings run and stops starting new settings once one is gone. It then
submits a new job for each lost server and runs the settings that are not done yet, in rounds, until
every setting is done.

While settings run, the script reads every server's /metrics each --metrics-seconds. It appends one
row per server to runs/round_robin/vllm_metrics.csv and prints the same numbers as one line per server.
The numbers show how busy each server is (running and waiting requests, KV cache usage), how fast it
works (generation and prefill tokens per second), and how much work it repeats (prefix cache hit rate,
preemptions).

Run it from a CPU job, in the environment that runs the project, since the vLLM jobs inherit that
environment. sbatch reads the account from $SBATCH_ACCOUNT.

python -m llm_bargain.round_robin \
  --partition gpu-preempt,gpu-preempt-highvram,gpu-highvram \
  --model "Qwen/Qwen3.5-0.8B=a16|l4|a4000|l40s|a40|a100" \
  --model "Qwen/Qwen3.5-2B=a16|l4|a4000|l40s|a40|a100" \
  --model "Qwen/Qwen3.5-4B=l4|l40s|a40|a100" \
  --model "Qwen/Qwen3.5-9B=l40s|a40|a100" \
  --n-parallel 48 --metrics-seconds 120 --no-status-text

To spread the round robin over several CPU jobs, start the servers once, then give each job the same
command with --server for every model, its own --shard, and the same --n-shards.
"""
import os
import sys
import argparse
import contextlib
import csv
import itertools
import multiprocessing
import traceback
import signal
import subprocess
import secrets
import time
import threading
import urllib.request
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import numpy as np
from llm_bargain.item import get_item_dataset, data_root


def make_settings(models: list[str], item_indices: list[int]) -> list[tuple[str, str, int]]:
  """Every (seller model, buyer model, item) combination, self play included."""
  settings = []
  for seller, buyer in itertools.product(models, models):
    for item_index in item_indices:
      settings.append((seller, buyer, item_index))
  return settings


def output_dir_for(seller: str, buyer: str, item_index: int) -> Path:
  # The item index is also the random seed, so every pairing negotiates the same scenarios for an item.
  pairing = f"{seller.split('/')[-1]}_vs_{buyer.split('/')[-1]}"
  return data_root() / "runs" / "round_robin" / pairing / f"item{item_index}_seed{item_index}"


def start_vllm_server(model_name, gpu_type, port, args) -> str:
  """
  Submit a Slurm job that serves the model, and return the job id. gpu_type is a GPU constraint such
  as a16, optionally followed by :N to split the model over N GPUs of one node with tensor parallelism.
  """
  log_dir = data_root() / "runs" / "round_robin" / "vllm_logs"
  log_dir.mkdir(parents=True, exist_ok=True)
  gpu_type, _, n_gpus = gpu_type.partition(":")
  n_gpus = int(n_gpus or 1)
  serve = f"uv run vllm serve {model_name} --port {port} --max-model-len {args.max_model_len} --max-num-seqs {args.max_num_seqs}"
  if n_gpus > 1:
    serve += f" --tensor-parallel-size {n_gpus}"
  command = [
    "sbatch", "--parsable",
    "--job-name", f"vllm_{model_name.split('/')[-1]}",
    "--partition", args.partition,
    "--nodes", "1",
    "--gpus", str(n_gpus),
    "--constraint", gpu_type,
    "--cpus-per-task", str(args.server_cpus*n_gpus),
    "--mem", "40G",
    "--time", f"{args.hours}:00:00",
    "--output", str(log_dir / f"{model_name.split('/')[-1]}_%j.log"),
    "--wrap", serve,
  ]
  # The job inherits this process's environment, which carries VLLM_API_KEY for vllm serve to require.
  result = subprocess.run(command, capture_output=True, text=True)
  if result.returncode != 0:
    raise RuntimeError(f"sbatch refused the vLLM job for {model_name}: {result.stderr.strip()}")
  return result.stdout.strip().split(";")[0]


def wait_for_vllm_server(job_id, port, timeout_hours) -> str:
  """Wait until the job runs and its server answers, then return the server's base URL."""
  deadline = time.time() + timeout_hours*3600
  while time.time() < deadline:
    result = subprocess.run(["squeue", "--noheader", "--jobs", job_id, "--format", "%T %N"], capture_output=True, text=True)
    fields = result.stdout.split()
    if not fields:
      raise RuntimeError(f"vLLM job {job_id} left the queue before its server came up. Its log is in runs/round_robin/vllm_logs.")

    state, node = fields[0], fields[1] if len(fields) > 1 else ""
    if state == "RUNNING":
      # The job can be running while vLLM is still loading the model, so ask the server itself.
      try:
        with urllib.request.urlopen(f"http://{node}:{port}/health", timeout=5) as response:
          if response.status == 200:
            return f"http://{node}:{port}/v1"
      except OSError:
        pass
    time.sleep(10)
  raise TimeoutError(f"vLLM job {job_id} was not serving after {timeout_hours} hours.")


def parse_vllm_metrics(text: str) -> dict[str, float]:
  """Sum each vllm: metric over its label sets, from the text a vLLM server serves at /metrics."""
  metrics = {}
  for line in text.splitlines():
    if not line.startswith("vllm:"):
      continue
    name = line.split("{")[0].split(" ")[0]
    metrics[name] = metrics.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
  return metrics


def metrics_row(before: dict, after: dict, seconds: float) -> dict:
  """
  Describe a server over one interval. The gauges come from the end of the interval, and the
  counters become rates over it. Prefill counts only the prompt tokens the prefix cache missed,
  since those are the ones the server computed.
  """
  # A restarted server starts its counters from zero.
  if after.get("vllm:generation_tokens_total", 0.0) < before.get("vllm:generation_tokens_total", 0.0):
    before = {}

  def change(name):
    return after.get(name, 0.0) - before.get(name, 0.0)

  queries = change("vllm:prefix_cache_queries_total")
  hits = change("vllm:prefix_cache_hits_total")
  return dict(
    running=after.get("vllm:num_requests_running", 0.0),
    waiting=after.get("vllm:num_requests_waiting", 0.0),
    kv_cache_usage=after.get("vllm:kv_cache_usage_perc", 0.0),
    generation_tokens_per_s=change("vllm:generation_tokens_total")/seconds,
    prefill_tokens_per_s=(change("vllm:prompt_tokens_total") - hits)/seconds,
    prefix_cache_hit_rate=hits/queries if queries > 0 else float("nan"),
    preemptions=change("vllm:num_preemptions_total"),
  )


def log_vllm_metrics(model_to_url, stop, interval_seconds, csv_path):
  """Each interval until stop is set, record every server's metrics in csv_path and print one line per server."""
  previous = {}
  is_new = not csv_path.exists()
  with open(csv_path, "a", newline="") as f:
    writer = None
    while not stop.wait(interval_seconds):
      for model_name, url in list(model_to_url.items()):
        try:
          with urllib.request.urlopen(url.removesuffix("/v1") + "/metrics", timeout=10) as response:
            metrics = parse_vllm_metrics(response.read().decode())
        except OSError:
          print(f"[metrics] {model_name}: no answer from {url}")
          continue

        # The first reading of a server only sets the baseline for its rates.
        now = time.time()
        key = (model_name, url)
        if key in previous:
          before, then = previous[key]
          row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), model=model_name, **metrics_row(before, metrics, now - then))
          if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if is_new:
              writer.writeheader()
          writer.writerow(row)
          f.flush()
          print(
            f"[metrics {row['time']}] {model_name.split('/')[-1]}: running {row['running']:.0f}, waiting {row['waiting']:.0f}"
            f" | KV cache {100*row['kv_cache_usage']:.0f}% | generation {row['generation_tokens_per_s']:.0f} tok/s"
            f" | prefill {row['prefill_tokens_per_s']:.0f} tok/s | prefix hits {100*row['prefix_cache_hit_rate']:.0f}%"
            f" | preemptions +{row['preemptions']:.0f}"
          )
        previous[key] = (metrics, now)


def server_is_running(job_id) -> bool:
  result = subprocess.run(["squeue", "--noheader", "--jobs", job_id, "--format", "%T"], capture_output=True, text=True)
  return result.stdout.strip() == "RUNNING"


def watch_servers(job_ids, stop, check_seconds):
  """Set stop as soon as one of the vLLM jobs is no longer running, or when the round sets it."""
  while not stop.wait(check_seconds):
    lost = [job_id for job_id in job_ids if not server_is_running(job_id)]
    if lost:
      print(f"vLLM job(s) {lost} stopped running. No new settings start until the servers are back.")
      stop.set()


def run_negotiation_in_worker(argv, log_path) -> int:
  """
  Run run_negotiation.py's main with argv inside a worker process, with its output in log_path.
  Return 0 on success and 1 on failure, like the script's exit code.
  """
  from llm_bargain import run_negotiation
  with open(log_path, "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    try:
      run_negotiation.main(argv)
      return 0
    except Exception:
      traceback.print_exc()
      return 1


def run_setting(setting, model_to_url, n_simulations, max_rounds, status_text, workers) -> bool:
  """Run one setting on one of the worker processes and return whether it succeeded."""
  seller, buyer, item_index = setting
  output_dir = output_dir_for(seller, buyer, item_index)
  command = [
    sys.executable, "-m", "llm_bargain.run_negotiation",
    "--num-simulations", str(n_simulations),
    "--max_rounds", str(max_rounds),
    "--item", str(item_index),
    "--random_seed", str(item_index),
    "--output-dir", str(output_dir),
    "--seller-model", seller,
    "--buyer-model", buyer,
    "--seller-base-url", model_to_url[seller],
    "--buyer-base-url", model_to_url[buyer],
    "--status-text" if status_text else "--no-status-text",
  ]

  # Each setting's output goes to its own log file, since many run at once. The worker gets the
  # arguments the script would get on the command line.
  output_dir.parent.mkdir(parents=True, exist_ok=True)
  returncode = workers.submit(run_negotiation_in_worker, command[3:], output_dir.parent / f"{output_dir.name}.log").result()

  # run_negotiation.py writes its files one by one, so DONE marks a setting whose files are all there.
  if returncode == 0:
    (output_dir / "DONE").touch()
  return returncode == 0


def run_all(todo, model_to_url, args, stop) -> int:
  """
  Run the settings in todo on args.n_parallel worker processes, and report progress as they finish.
  One thread per worker hands out the settings, so a setting starts only while stop is unset. Once
  stop is set, settings that have not started are skipped. Return the number of settings that
  succeeded.
  """
  def run(setting):
    if stop.is_set():
      return None
    try:
      return run_setting(setting, model_to_url, args.n_simulations, args.max_rounds, args.status_text, workers)
    except BrokenProcessPool:
      # A worker died outside Python, for example when the job ran out of memory, and the pool can run
      # nothing more. Ending the round lets the next one start a fresh pool.
      if not stop.is_set():
        print(f"A worker process died while running {setting}. The round ends, and the next round starts new workers.")
      stop.set()
      return False

  start = time.time()
  n_finished = 0
  n_succeeded = 0
  # The workers start fresh interpreters, since a forked copy of this process would inherit its threads.
  with ProcessPoolExecutor(max_workers=args.n_parallel, mp_context=multiprocessing.get_context("spawn")) as workers, \
       ThreadPoolExecutor(max_workers=args.n_parallel) as executor:
    future_to_setting = {executor.submit(run, s): s for s in todo}

    # Report each setting as soon as it finishes, in whatever order that happens. If this loop is
    # interrupted, stop keeps the executor from starting the settings still queued while it shuts down.
    try:
      for future in as_completed(future_to_setting):
        setting, succeeded = future_to_setting[future], future.result()
        if succeeded is None:
          continue
        n_finished += 1
        n_succeeded += succeeded
        if not succeeded:
          print(f"FAILED {setting}, see {output_dir_for(*setting)}.log")
        hours = (time.time() - start)/3600
        print(f"{n_finished}/{len(todo)} finished, {n_finished - n_succeeded} failed, {hours:.2f} h elapsed, {hours/n_finished*(len(todo) - n_finished):.2f} h left")
    except BaseException:
      stop.set()
      raise

  return n_succeeded


if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="Run the round robin between several Qwen3.5 models.")
  parser.add_argument("--model", action="append", default=[], help="MODEL=GPU_TYPE or MODEL=GPU_TYPE:N. Start a vLLM server for the model on one GPU, or on N GPUs of one node")
  parser.add_argument("--server", action="append", default=[], help="MODEL=URL of a vLLM server that is already running")
  parser.add_argument("--partition", default="gpu-preempt", help="Slurm partition for the vLLM jobs")
  parser.add_argument("--hours", type=int, default=8, help="Time limit of each vLLM job. gpu-preempt ends jobs at 8 hours")
  parser.add_argument("--server-cpus", type=int, default=2, help="CPUs for each vLLM job")
  parser.add_argument("--server-check-seconds", type=float, default=60, help="How often to check that the vLLM jobs are still running")
  parser.add_argument("--metrics-seconds", type=float, default=120, help="How often to record and print each server's metrics")
  parser.add_argument("--max-num-seqs", type=int, default=64, help="Requests each vLLM server runs at once")
  parser.add_argument("--max-model-len", type=int, default=8192, help="Longest prompt plus reply each vLLM server accepts")
  parser.add_argument("--split", default="test", help="Split of the item dataset to negotiate over")
  parser.add_argument("--n-simulations", type=int, default=3, help="Negotiations per setting")
  parser.add_argument("--max-rounds", type=int, default=10, help="Max rounds per negotiation")
  parser.add_argument("--status-text", action=argparse.BooleanOptionalAction, default=True, help="Close each observation with a line that gives the turn number and says which offer is open")
  parser.add_argument("--n-parallel", type=int, default=16, help="Worker processes, each running one setting at a time")
  parser.add_argument("--shard", type=int, default=0, help="Which slice of the settings this call runs")
  parser.add_argument("--n-shards", type=int, default=1, help="How many slices the settings are split into")
  parser.add_argument("--limit", type=int, default=None, help="Run at most this many settings, for a smoke test")
  parser.add_argument("--random_seed", type=int, default=0, help="Seed for the order the settings run in")
  args = parser.parse_args()

  model_to_gpu = dict(model.split("=", 1) for model in args.model)
  model_to_url = dict(server.split("=", 1) for server in args.server)
  models = list(model_to_gpu) + list(model_to_url)
  if not models:
    parser.error("Give at least one --model or --server.")

  # Slurm ends a job with SIGTERM and kills it soon after, before the settings in flight can finish, so
  # the handler cancels the vLLM jobs itself and then exits.
  model_to_job = {}

  def stop_on_sigterm(signum, frame):
    for job_id in model_to_job.values():
      subprocess.run(["scancel", job_id])
    sys.exit(f"Stopped by signal {signum}.")

  signal.signal(signal.SIGTERM, stop_on_sigterm)

  # The servers this script starts share a fresh API key, so only these negotiations can use them.
  # run_negotiation.py and vllm serve both read it from VLLM_API_KEY.
  if model_to_gpu:
    os.environ.setdefault("VLLM_API_KEY", secrets.token_hex(16))

  items_df = get_item_dataset()
  item_indices = list(items_df[items_df.split == args.split].index)
  settings = make_settings(models, item_indices)

  # Shuffle so that the settings running at any moment are spread over all pairings, and so every
  # server has work. Every shard shuffles with the same seed, so the shards split one shared order.
  order = np.random.default_rng(args.random_seed).permutation(len(settings))
  settings = [settings[int(i)] for i in order]
  settings = settings[args.shard::args.n_shards]

  def not_done():
    return [s for s in settings if not (output_dir_for(*s) / "DONE").exists()]

  def to_run():
    todo = not_done()
    return todo if args.limit is None else todo[:args.limit]

  print(f"{len(models)} models, {len(item_indices)} items, {len(settings)} settings in this shard, {len(to_run())} to run")

  # The vLLM jobs whose servers have answered, so a lost one is known to have worked.
  served = set()
  try:
    for round_index in itertools.count(1):
      todo = to_run()
      if not todo:
        break

      # Start a vLLM job for every model that has none running. Each model keeps its own port, since
      # two servers can land on one node.
      for port, (model_name, gpu_type) in enumerate(model_to_gpu.items(), start=8000):
        if model_name in model_to_job and server_is_running(model_to_job[model_name]):
          continue
        if model_name in model_to_job:
          subprocess.run(["scancel", model_to_job[model_name]])
        model_to_job[model_name] = start_vllm_server(model_name, gpu_type, port, args)
        print(f"Submitted vLLM job {model_to_job[model_name]} for {model_name} on {gpu_type}")

      try:
        for port, model_name in enumerate(model_to_gpu, start=8000):
          model_to_url[model_name] = wait_for_vllm_server(model_to_job[model_name], port, args.hours)
          served.add(model_to_job[model_name])
          print(f"{model_name} is serving at {model_to_url[model_name]}")
      except RuntimeError:
        # A server that has served can reach its time limit while another one starts, and the next round
        # replaces it. A job that never served points at a problem that a restart does not fix.
        if any(job_id in served and not server_is_running(job_id) for job_id in model_to_job.values()):
          print("A vLLM job that was serving ended while the servers restarted. The next round replaces it.")
          continue
        raise

      print(f"Round {round_index}. {len(todo)} settings to run.")
      stop = threading.Event()
      watcher = threading.Thread(target=watch_servers, args=(list(model_to_job.values()), stop, args.server_check_seconds), daemon=True)
      watcher.start()
      # The metrics logger has its own stop, so that it keeps recording while a round drains after a lost server.
      metrics_stop = threading.Event()
      metrics_path = data_root() / "runs" / "round_robin" / "vllm_metrics.csv"
      metrics_path.parent.mkdir(parents=True, exist_ok=True)
      logger = threading.Thread(target=log_vllm_metrics, args=(dict(model_to_url), metrics_stop, args.metrics_seconds, metrics_path), daemon=True)
      logger.start()
      try:
        n_succeeded = run_all(todo, model_to_url, args, stop)
      finally:
        stop.set()
        metrics_stop.set()
      watcher.join()
      logger.join()

      # Servers given with --server cannot be restarted, and a smoke test runs once, so they get one round.
      if not model_to_gpu or args.limit is not None:
        break
      # A round with no successes points at a problem that restarting the servers does not fix.
      if n_succeeded == 0:
        raise RuntimeError("A whole round finished without a single setting succeeding. See the setting logs.")

    print(f"Finished. {len(not_done())} of {len(settings)} settings in this shard are not done yet. Run the same command again to run them.")
  finally:
    # Release the GPUs even when the round robin fails or is interrupted.
    for job_id in model_to_job.values():
      subprocess.run(["scancel", job_id])
