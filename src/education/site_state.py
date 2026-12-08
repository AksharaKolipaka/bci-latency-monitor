"""Persistent setup and result state; explicit run requests are idempotent."""
import uuid
from src.studies import StudySpec


def lesson(session, kind):
    key = 'final_' + kind
    if key not in session:
        session[key] = {'investigation': 'minimal', 'extended': False, 'capacity': False,
            'batches': 64, 'repetitions': 1, 'deadline': 5, 'attempts': {},
            'run_request': None, 'study_id': None, 'result': None,
            'result_context': None, 'status': None, 'error': None}
    return session[key]


def spec_for(kind, flow, historical=False):
    return StudySpec(kind, investigation=flow['investigation'] if kind == 'overhead' else None,
        repetitions=5 if historical else flow['repetitions'],
        batches=256 if historical else flow['batches'],
        extended=flow['extended'] if kind == 'channels' or (kind == 'overhead' and flow['investigation'] == 'payload') else False,
        include_unpaced=flow['capacity'] if kind == 'channels' or (kind == 'overhead' and flow['investigation'] == 'minimal') else None)


def selection(kind, flow, historical=False):
    return {'kind': kind, 'spec': spec_for(kind, flow, historical).to_dict()}


def new_request(flow):
    """Called only by a deliberate Run button click, never by a page rerun."""
    flow['run_request'] = uuid.uuid4().hex


def submit_study(kind, flow, service, owner):
    if flow.get('study_id') and (flow.get('status') or {}).get('state') in ('planned', 'queued', 'running'):
        return next((a for a in flow['attempts'].values() if a['study_id'] == flow['study_id']), {'state':'already_running','study_id':flow['study_id']})
    if flow['run_request'] is None:
        new_request(flow)
    token = flow['run_request']
    if token in flow['attempts']:
        return flow['attempts'][token]
    context = selection(kind, flow)
    attempt = {'state': 'reserved', 'study_id': None, 'context': context}
    flow['attempts'][token] = attempt
    try:
        identifier = service.create(owner, spec_for(kind, flow))
        attempt.update(state='submitted', study_id=identifier)
        flow.update(study_id=identifier, status={'state':'planned'}, error=None, pending_context=context)
    except Exception as exc:
        attempt['state'] = 'failed'
        flow['error'] = str(exc)
    return attempt
