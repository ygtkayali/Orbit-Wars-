from main_agent.agent import agent as _agent
from main_agent.trace import DEBUG_TRACE


def agent(obs):
    import main_agent.trace as trace_module

    trace_module.DEBUG_TRACE = DEBUG_TRACE
    return _agent(obs)
