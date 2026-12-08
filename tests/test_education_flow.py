"""A selected research control is available without prerequisite learner forms."""
import pytest

from test_final_website import site,enter

pytestmark = pytest.mark.local_assets
from src.education.site_content import OVERHEAD_STEPS


def test_research_selection_has_one_real_run_action_and_no_previous_results(site):
    app,_=site;enter(app,'overhead')
    assert [h.value for h in app.header]==list(OVERHEAD_STEPS)
    assert not app.button(key='run_overhead').disabled
    assert not any(b.label=='View Validated Previous Results' for b in app.button)
    assert not app.radio and not app.get('form') and not app.get('plotly_chart')
    for arm in ('minimal','payload','compute'):
        app.button(key='choose_overhead_'+arm).click().run()
        assert app.session_state['final_overhead']['investigation']==arm
        assert not app.exception
