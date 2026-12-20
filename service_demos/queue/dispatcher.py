# dispatcher.py
import requests
import time
import random
import os
import json
import sys
import xml.etree.ElementTree as ET

QUEUE_SERVER_URL = os.environ.get("QUEUE_SERVER_URL", "http://127.0.0.1:5000")

# Optional: point this at the flask agent web service (flask_web_service.py)
# to execute real workflows via its REST API. If unset, execution is simulated.
AGENT_SERVICE_URL = os.environ.get("AGENT_SERVICE_URL", "")


def _parse_agent_response(xml_text):
    """Parse the /execute/<agent> XML reply into (status, results, log).

    Returns (status_value:int, results:dict, log_text:str).
    status_value: 0 = success, 1 = application failure, -1 = no response.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return -1, {}, f"Unparseable response from agent service: {xml_text[:500]}"

    status_el = root.find('status')
    status_value = 1
    status_dict = {}
    if status_el is not None:
        value_el = status_el.find('value')
        if value_el is not None and value_el.text is not None:
            try:
                status_value = int(value_el.text.strip())
            except ValueError:
                status_value = 1
        reason_el = status_el.find('reason')
        if reason_el is not None and reason_el.text:
            status_dict['reason'] = reason_el.text.strip()
        context_el = status_el.find('context')
        if context_el is not None and context_el.text:
            status_dict['context'] = context_el.text.strip()

    results = {}
    results_el = root.find('results')
    if results_el is not None:
        for child in results_el:
            results[child.tag] = (child.text or "")

    log_el = root.find('log')
    log_text = log_el.text if (log_el is not None and log_el.text) else ""

    return status_value, results, log_text, status_dict


def execute_workflow(workflow_name, initial_tape, verbose_level=1):
    """Execute a workflow and return (status, log_text, results, status_dict).

    status is 'success' or 'failed' — the same contract the queue server
    expects on /update_status. log_text carries the full execution log
    (the CDATA <log> block from the REST reply, or the simulated trace).
    results is a dict of output_name -> value. status_dict has value/reason/context.
    verbose_level: 0=quiet, 1=normal, 2=verbose, 3=debug
    """
    worker_id = os.getpid()

    if not AGENT_SERVICE_URL:
        # --- Simulated execution (demo mode) ---
        if verbose_level >= 1:
            print(f"  [Worker {worker_id}] Executing workflow '{workflow_name}' (simulated)...")
            print(f"  [Worker {worker_id}] Initial Tape: {initial_tape}")
        time.sleep(random.randint(2, 6))
        if random.random() < 0.3:  # 30% chance of failure to exercise retries
            return "failed", "Simulated failure (random)", {}, {'value': 1, 'reason': 'simulated'}
        return "success", "Simulated success", {'output': 'simulated_value'}, {'value': 0}

    # --- Real execution via the flask agent web service ---
    # Agent names may contain slashes (e.g. /api/ai/get_ollama_response/v1.0).
    # The web service treats the path after /execute/ as the agent name.
    # We just pass it through directly; Flask/Werkzeug will handle the routing.
    url = f"{AGENT_SERVICE_URL.rstrip('/')}/execute/{workflow_name}"
    
    # Add verbose level as a query parameter
    params = dict(initial_tape)
    params['_verbose'] = str(verbose_level)
    try:
        response = requests.get(url, params=params, timeout=300)
    except requests.exceptions.RequestException as e:
        return "failed", f"Agent service request failed: {e}", {}, {'value': -1, 'reason': str(e)}

    if response.status_code != 200:
        return "failed", f"Agent service HTTP {response.status_code}: {response.text[:500]}", {}, {'value': response.status_code}

    status_value, results, log_text, status_dict = _parse_agent_response(response.text)
    if status_value == 0:
        return "success", log_text, results, status_dict
    return "failed", log_text, results, status_dict


def main():
    worker_id = os.getpid()
    print(f"[+] Dispatcher worker {worker_id} started. Polling for jobs...")
    while True:
        try:
            # 1. Ask for a job
            response = requests.get(f"{QUEUE_SERVER_URL}/get_job", timeout=10)

            if response.status_code == 200:  # We got a job
                job = response.json()
                verbose_level = job.get('verbose', 1)
                print(f"[>] Worker {worker_id} picked up job {job['id']} (verbose={verbose_level}).")

                # 2. Execute the workflow
                status, log_text, results, status_dict = execute_workflow(job['workflow'], job['initial_tape'], verbose_level)

                # 3. Report back the status, log, final tape, and status dict
                requests.post(
                    f"{QUEUE_SERVER_URL}/update_status/{job['id']}",
                    json={"status": status, "log": log_text, "final_tape": results, "status_dict": status_dict}
                )
            elif response.status_code == 204:  # No jobs available
                time.sleep(3)  # Wait before polling again
            else:
                print(f"[!] Error contacting queue server: {response.status_code}")
                time.sleep(10)

        except requests.exceptions.RequestException as e:
            print(f"[X] Cannot connect to queue server: {e}")
            time.sleep(15)


if __name__ == "__main__":
    main()
