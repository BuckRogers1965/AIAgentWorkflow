# queue_server.py
import argparse
import sys
from flask import Flask, request, jsonify, render_template  # <-- IMPORT render_template
from collections import deque
import uuid
import threading
import time
import json
import os
import shutil
from datetime import datetime, timezone

app = Flask(__name__)

# --- Paths for config files managed via the dashboard ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHED_FILE = os.path.join(BASE_DIR, 'sched.json')
WATCH_FILE = os.path.join(BASE_DIR, 'watch_config.json')

# --- Loaded agent chart (set at startup from --config / --service) ---
CONFIG_FILE = os.path.join(BASE_DIR, '..', '..', 'config.json')
SERVICE_TAG = ''
AGENTS = {}          # name -> agent config (filtered by SERVICE_TAG if set)
AGENT_TYPES = {}     # name -> type string from chart

# --- In-memory data stores ---
PENDING_JOBS = deque()
RUNNING_JOBS = {}
COMPLETED_JOBS = deque(maxlen=100)
FAILED_JOBS = deque(maxlen=100)
data_lock = threading.Lock()

# --- Durable run log (JSONL: one record per terminal run) ---
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
RUN_LOG_FILE = os.path.join(LOG_DIR, 'runs.jsonl')
RUN_LOG_MAX_RECORDS = 1000
RUN_OUTPUT_DIR = os.path.join(LOG_DIR, 'outputs')  # for per-workflow output mapping
_run_log = deque(maxlen=RUN_LOG_MAX_RECORDS)
_log_lock = threading.Lock()

def _utcnow_iso():
    """Current UTC time as ISO-8601 string with explicit Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

def _write_output_file(workflow, output_name, content):
    """Write output content to a file if a mapping exists for this workflow/output.
    
    Mapping is defined in output_mappings.json (loaded at startup).
    Returns the file path if written, else None.
    """
    try:
        with open(os.path.join(BASE_DIR, 'output_mappings.json'), 'r') as f:
            mappings = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    
    # Look for exact match, then wildcard by workflow
    mapping = mappings.get(workflow, {})
    if not mapping and '*' in mappings:
        mapping = mappings['*']
    
    file_pattern = mapping.get(output_name) or mapping.get('*')
    if not file_pattern:
        return None
    
    # Expand date template if present (e.g., {date} -> YYYY-MM-DD)
    date_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    file_path = file_pattern.replace('{date}', date_str)
    
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            f.write(content)
        print(f"[*] Output '{output_name}' from '{workflow}' written to {file_path}")
        return file_path
    except OSError as e:
        print(f"[X] Failed to write output file for {workflow}/{output_name}: {e}")
        return None

def _append_run_log(record):
    """Append a terminal-run record to the durable JSONL log and memory."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(RUN_LOG_FILE, 'a') as f:
            f.write(json.dumps(record) + '\n')
    except OSError as e:
        print(f"[X] Failed to write run log: {e}")
    with _log_lock:
        _run_log.appendleft(record)

def _load_run_log():
    """Load the most recent records from the durable log at startup."""
    try:
        with open(RUN_LOG_FILE, 'r') as f:
            lines = f.readlines()[-RUN_LOG_MAX_RECORDS:]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                _run_log.appendleft(json.loads(line))
            except json.JSONDecodeError:
                continue
        print(f"[*] Loaded {len(_run_log)} historical run records from {RUN_LOG_FILE}")
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"[X] Failed to load run log: {e}")

def _read_json_file(path):
    """Read a JSON file, returning (data, error)."""
    try:
        with open(path, 'r') as f:
            return json.load(f), None
    except FileNotFoundError:
        return [], None
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON in {os.path.basename(path)}: {e}"
    except OSError as e:
        return None, f"Could not read {os.path.basename(path)}: {e}"

def _load_output_mappings():
    """Load output_mappings.json if it exists."""
    try:
        with open(os.path.join(BASE_DIR, 'output_mappings.json'), 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def _backup_and_write_json(path, data):
    """Back up the existing file, then write new JSON. Returns error string or None."""
    try:
        if os.path.exists(path):
            shutil.copy2(path, path + '.bak')
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
            f.write('\n')
        return None
    except OSError as e:
        return f"Could not write {os.path.basename(path)}: {e}"

def load_agents(config_path, service_tag=''):
    """Load the agent chart from config.json, optionally filtered by web_services tag.

    Returns (agents dict, errors list). agents maps name -> agent config.
    """
    errors = []
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        errors.append(f"Config file not found: {config_path}")
        return {}, errors
    except json.JSONDecodeError as e:
        errors.append(f"Invalid JSON in {config_path}: {e}")
        return {}, errors

    all_agents = config.get('agents', {})
    if service_tag:
        filtered = {name: a for name, a in all_agents.items()
                    if service_tag in a.get('web_services', [])}
    else:
        filtered = dict(all_agents)

    for name, agent in filtered.items():
        AGENT_TYPES[name] = agent.get('type', 'unknown')
    AGENTS.update(filtered)
    return filtered, errors

def validate_schedule(agents):
    """Check sched.json entries against loaded agents. Returns (ok_entries, bad_entries)."""
    ok, bad = [], []
    try:
        with open(SCHED_FILE, 'r') as f:
            entries = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ok, bad
    for entry in entries:
        wf = entry.get('workflow', '')
        if wf in agents:
            ok.append(entry)
        else:
            bad.append(entry)
    return ok, bad

@app.route('/schedule', methods=['POST'])
def schedule_job():
    job_data = request.json
    if not job_data or 'workflow' not in job_data:
        return jsonify({"error": "Invalid job data"}), 400
    job_id = str(uuid.uuid4())
    verbose = job_data.get('verbose', 1)
    job = {
        "id": job_id, "workflow": job_data['workflow'],
        "initial_tape": job_data.get('initial_tape', {}), "status": "pending",
        "retry_count": job_data.get('retry_count', 3), "submitted_at": _utcnow_iso(),
        "verbose": verbose
    }
    with data_lock:
        PENDING_JOBS.append(job)
    print(f"[*] Job {job_id} scheduled for workflow '{job['workflow']}' (verbose={verbose}).")
    return jsonify({"message": "Job scheduled successfully", "job_id": job_id}), 201

@app.route('/get_job', methods=['GET'])
def get_job():
    with data_lock:
        if not PENDING_JOBS:
            return jsonify({}), 204
        job = PENDING_JOBS.popleft()
        job['status'] = 'running'
        job['started_at'] = _utcnow_iso()
        RUNNING_JOBS[job['id']] = job
        print(f"[>] Job {job['id']} dispatched.")
        return jsonify(job)

@app.route('/update_status/<job_id>', methods=['POST'])
def update_status(job_id):
    update_data = request.json
    status = update_data.get('status')
    run_log = update_data.get('log', '')
    final_tape = update_data.get('final_tape', {})
    status_dict = update_data.get('status_dict', {})
    
    with data_lock:
        if job_id not in RUNNING_JOBS:
            return jsonify({"error": "Job not found or not running"}), 404
        job = RUNNING_JOBS.pop(job_id)
        job['completed_at'] = _utcnow_iso()
        job['final_status'] = status
        job['run_log'] = run_log
        job['final_tape'] = final_tape
        job['status_dict'] = status_dict
        
        if status == 'success':
            COMPLETED_JOBS.appendleft(job)
            record = {
                'id': job_id, 'workflow': job['workflow'], 'status': 'success',
                'initial_tape': job['initial_tape'], 'final_tape': final_tape,
                'status_dict': status_dict,
                'submitted_at': job['submitted_at'],
                'started_at': job.get('started_at'), 'completed_at': job['completed_at'],
                'retry_count': job['retry_count'], 'verbose': job.get('verbose', 1), 'log': run_log,
            }
            # Write output files if mappings exist
            for out_name, out_content in final_tape.items():
                _write_output_file(job['workflow'], out_name, str(out_content))
            _append_run_log(record)
            print(f"[+] Job {job_id} completed successfully.")
        elif status == 'failed':
            if job['retry_count'] > 0:
                job['retry_count'] -= 1
                job['status'] = 'pending'
                PENDING_JOBS.append(job)
                print(f"[!] Job {job_id} failed. Retrying ({job['retry_count']} left)...")
            else:
                FAILED_JOBS.appendleft(job)
                record = {
                    'id': job_id, 'workflow': job['workflow'], 'status': 'failed',
                    'initial_tape': job['initial_tape'], 'final_tape': final_tape,
                    'status_dict': status_dict,
                    'submitted_at': job['submitted_at'],
                    'started_at': job.get('started_at'), 'completed_at': job['completed_at'],
                    'retry_count': job['retry_count'], 'log': run_log,
                }
                _append_run_log(record)
                print(f"[X] Job {job_id} failed permanently.")
        else:
            return jsonify({"error": "Invalid status"}), 400
    return jsonify({"message": "Status updated"}), 200

@app.route('/status')
def status_page():
    """
    Renders the status page using a proper HTML template.
    This is the robust and correct way to generate HTML in Flask.
    """
    with data_lock:
        # Create copies of the data to pass to the template
        pending = list(PENDING_JOBS)
        running = list(RUNNING_JOBS.values())
        completed = list(COMPLETED_JOBS)
        failed = list(FAILED_JOBS)

    # Pass the data to the template for safe rendering
    return render_template(
        'status.html',
        now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        running_jobs=running,
        pending_jobs=pending,
        completed_jobs=completed,
        failed_jobs=failed
    )

# --- Dashboard API: run history ---

@app.route('/api/runs', methods=['GET'])
def api_runs():
    """List terminal runs from the durable log, newest first.
    Optional filters: ?workflow=<name>&status=<success|failed>&limit=<n>"""
    workflow = request.args.get('workflow')
    status = request.args.get('status')
    try:
        limit = int(request.args.get('limit', 100))
    except ValueError:
        limit = 100
    limit = max(1, min(limit, RUN_LOG_MAX_RECORDS))

    with _log_lock:
        records = list(_run_log)

    if workflow:
        records = [r for r in records if r.get('workflow') == workflow]
    if status:
        records = [r for r in records if r.get('status') == status]

    return jsonify({'runs': records[:limit], 'total': len(records)})

@app.route('/api/runs/<job_id>', methods=['GET'])
def api_run_detail(job_id):
    """Full record for one run, including the execution log."""
    with _log_lock:
        for record in _run_log:
            if record.get('id') == job_id:
                return jsonify(record)
    return jsonify({'error': 'Run not found'}), 404

# --- Dashboard API: schedule config (cron jobs) ---

@app.route('/api/schedule', methods=['GET'])
def api_get_schedule():
    data, err = _read_json_file(SCHED_FILE)
    if err:
        return jsonify({'error': err}), 500
    return jsonify({'schedule': data})

@app.route('/api/schedule', methods=['POST'])
def api_put_schedule():
    data = request.json
    if not isinstance(data, list):
        return jsonify({'error': 'Schedule must be a JSON array of job objects'}), 400
    err = _backup_and_write_json(SCHED_FILE, data)
    if err:
        return jsonify({'error': err}), 500
    print("[*] sched.json updated via dashboard; scheduler will hot-reload.")
    return jsonify({'message': 'Schedule updated', 'jobs': len(data)}), 200

# --- Dashboard API: watcher config ---

@app.route('/api/watch', methods=['GET'])
def api_get_watch():
    data, err = _read_json_file(WATCH_FILE)
    if err:
        return jsonify({'error': err}), 500
    return jsonify({'watch': data})

@app.route('/api/watch', methods=['POST'])
def api_put_watch():
    data = request.json
    if not isinstance(data, list):
        return jsonify({'error': 'Watch config must be a JSON array of watcher objects'}), 400
    err = _backup_and_write_json(WATCH_FILE, data)
    if err:
        return jsonify({'error': err}), 500
    print("[*] watch_config.json updated via dashboard; file watcher will pick it up on restart.")
    return jsonify({'message': 'Watch config updated', 'watchers': len(data)}), 200

# --- Dashboard pages ---

def _duration(run):
    """Human-readable duration between started_at and completed_at."""
    try:
        start = datetime.fromisoformat(run['started_at'].replace('Z', '+00:00'))
        end = datetime.fromisoformat(run['completed_at'].replace('Z', '+00:00'))
        secs = (end - start).total_seconds()
        if secs >= 1:
            return f"{secs:.1f}s"
        return f"{secs*1000:.0f}ms"
    except (KeyError, TypeError, ValueError):
        return None

def _format_utc_for_display(iso_str):
    """Convert UTC ISO string to local timezone for display."""
    try:
        dt = datetime.fromisoformat(iso_str.replace('Z', '+00:00'))
        return dt.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    except (ValueError, TypeError):
        return iso_str

@app.route('/')
def dashboard_home():
    with data_lock:
        pending = list(PENDING_JOBS)
        running = list(RUNNING_JOBS.values())
        completed = list(COMPLETED_JOBS)
        failed = list(FAILED_JOBS)
    return render_template('status.html', page='status',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           running_jobs=running, pending_jobs=pending,
                           completed_jobs=completed, failed_jobs=failed,
                           format_utc=_format_utc_for_display)

@app.route('/runs')
def dashboard_runs():
    workflow = request.args.get('workflow')
    status = request.args.get('status')
    with _log_lock:
        records = list(_run_log)
    if workflow:
        records = [r for r in records if r.get('workflow') == workflow]
    if status:
        records = [r for r in records if r.get('status') == status]
    for r in records:
        r['duration'] = _duration(r)
    return render_template('runs.html', page='runs',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           runs=records[:200], total=len(records),
                           filters={'workflow': workflow or '', 'status': status or ''},
                           format_utc=_format_utc_for_display)

@app.route('/runs/<job_id>')
def dashboard_run_detail(job_id):
    with _log_lock:
        for record in _run_log:
            if record.get('id') == job_id:
                record['duration'] = _duration(record)
                return render_template('run_detail.html', page='runs',
                                       now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                       run=record, format_utc=_format_utc_for_display)
    return render_template('run_detail.html', page='runs',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           run=None), 404

@app.route('/schedule')
def dashboard_schedule():
    data, err = _read_json_file(SCHED_FILE)
    if err:
        return f"<pre>{err}</pre>", 500
    return render_template('schedule.html', page='schedule',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           schedule=data)

@app.route('/watch')
def dashboard_watch():
    data, err = _read_json_file(WATCH_FILE)
    if err:
        return f"<pre>{err}</pre>", 500
    return render_template('watch.html', page='watch',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           watch=data)

# --- Dashboard API + page: agents ---

def _agents_list():
    result = []
    for name in sorted(AGENTS.keys()):
        agent = AGENTS[name]
        result.append({
            'name': name,
            'type': AGENT_TYPES.get(name, 'unknown'),
            'help': agent.get('help', ''),
            'inputs': agent.get('inputs', []),
            'optional_inputs': agent.get('optional_inputs', []),
            'outputs': agent.get('outputs', []),
        })
    return result

@app.route('/api/agents', methods=['GET'])
def api_agents():
    """List loaded agents (filtered by the active service tag, if any)."""
    return jsonify({'agents': _agents_list(), 'service_tag': SERVICE_TAG,
                    'total': len(AGENTS)})

@app.route('/agents')
def dashboard_agents():
    import re
    from collections import defaultdict
    
    sched_ok, sched_bad = validate_schedule(AGENTS)
    agents_list = _agents_list()
    
    # Group agents by base name (strip /vX.Y suffix)
    groups = defaultdict(list)
    for agent in agents_list:
        name = agent['name']
        # Match patterns like /api/ai/get_ollama_response/v1.0 or /data/dictionary/merge/v1.1
        m = re.match(r'^(.+)/v(\d+)\.(\d+)$', name)
        if m:
            base = m.group(1)
            major, minor = int(m.group(2)), int(m.group(3))
            # Store version info for sorting
            agent['_base'] = base
            agent['_major'] = major
            agent['_minor'] = minor
            groups[base].append(agent)
        else:
            # No version suffix, use the full name as base
            agent['_base'] = name
            agent['_major'] = 0
            agent['_minor'] = 0
            groups[name].append(agent)
    
    # Sort versions within each group (highest first) and select latest
    agent_groups = {}
    for base, versions in groups.items():
        # Sort by (major, minor) descending
        versions.sort(key=lambda v: (v['_major'], v['_minor']), reverse=True)
        # Store the sorted list; template will show dropdown and default to latest
        agent_groups[base] = versions
    
    return render_template('agents.html', page='agents',
                           now=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           agents=agents_list, agent_groups=agent_groups,
                           service_tag=SERVICE_TAG,
                           sched_ok=sched_ok, sched_bad=sched_bad)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Queue server with dashboard.')
    parser.add_argument('--config', default=CONFIG_FILE,
                        help='Path to the agent chart config.json')
    parser.add_argument('--service', default=SERVICE_TAG,
                        help='Only load agents whose web_services list contains this tag')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()

    agents, errors = load_agents(args.config, args.service)
    if errors:
        for e in errors:
            print(f"[X] {e}")
        sys.exit(1)
    print(f"[*] Loaded {len(agents)} agents from {args.config}" +
          (f" (service tag: {args.service})" if args.service else " (all agents)"))

    _load_run_log()
    print("[+] Queue Server starting on http://127.0.0.1:" + str(args.port))
    print("[+] Dashboard: http://127.0.0.1:" + str(args.port) + "/ (status, runs, schedule, watch, agents)")
    print("[+] Legacy status page: http://127.0.0.1:" + str(args.port) + "/status")
    print(f"[+] Durable run log: {RUN_LOG_FILE}")
    app.run(host='127.0.0.1', port=args.port)