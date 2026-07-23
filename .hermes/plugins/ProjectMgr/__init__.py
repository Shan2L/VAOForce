from .schema import (
    CLOSE_PROJECT_SCHEMA,
    CONSOLIDATE_PROJECT_EXPERIENCES_SCHEMA,
    CREATE_PROJECT_SCHEMA,
    GET_ACTIVE_PROJECT_SCHEMA,
    GET_PROJECT_SCHEMA,
    GET_PROJECT_PROGRESS_CARD_SCHEMA,
    LIST_PROJECTS_SCHEMA,
    RATE_PROJECT_EXPERIENCE_SCHEMA,
    RECALL_PROJECT_EXPERIENCE_SCHEMA,
    RECORD_PROJECT_TOOL_EVENT_SCHEMA,
    RECORD_PROJECT_STEP_SCHEMA,
    RESTART_PROJECT_SCHEMA,
    SPEAK_TO_PROJECT_MANAGER_SCHEMA,
    TALK_TO_PROJECT_MANAGER_SCHEMA,
    UPDATE_PROJECT_GOAL_SCHEMA,
    USE_PROJECT_EXPERIENCE_SCHEMA,
)
from .tool import (
    close_project,
    consolidate_project_experiences,
    create_project,
    get_active_project,
    get_project,
    get_project_progress_card,
    list_projects,
    rate_project_experience,
    recall_project_experience,
    record_project_tool_event,
    record_project_step,
    restart_project,
    speak_to_project_manager,
    talk_to_project_manager,
    update_project_goal,
    use_project_experience,
)


def register(ctx):
    ctx.register_tool(
        name="create_project",
        toolset="ProjectMgr",
        schema=CREATE_PROJECT_SCHEMA,
        handler=create_project,
        description="Create one active VAOForce project with a user-facing project code.",
    )
    ctx.register_tool(
        name="get_active_project",
        toolset="ProjectMgr",
        schema=GET_ACTIVE_PROJECT_SCHEMA,
        handler=get_active_project,
        description="Return the current active VAOForce project and progress nodes.",
    )
    ctx.register_tool(
        name="get_project_progress_card",
        toolset="ProjectMgr",
        schema=GET_PROJECT_PROGRESS_CARD_SCHEMA,
        handler=get_project_progress_card,
        description="Read the active project progress card before running project work.",
    )
    ctx.register_tool(
        name="get_project",
        toolset="ProjectMgr",
        schema=GET_PROJECT_SCHEMA,
        handler=get_project,
        description="Get a VAOForce managed project by code or UUID.",
    )
    ctx.register_tool(
        name="list_projects",
        toolset="ProjectMgr",
        schema=LIST_PROJECTS_SCHEMA,
        handler=list_projects,
        description="List VAOForce managed projects.",
    )
    ctx.register_tool(
        name="restart_project",
        toolset="ProjectMgr",
        schema=RESTART_PROJECT_SCHEMA,
        handler=restart_project,
        description="Restart a project without a final summary/report after user confirmation.",
    )
    ctx.register_tool(
        name="update_project_goal",
        toolset="ProjectMgr",
        schema=UPDATE_PROJECT_GOAL_SCHEMA,
        handler=update_project_goal,
        description="Update a project goal with a required audit reason.",
    )
    ctx.register_tool(
        name="record_project_step",
        toolset="ProjectMgr",
        schema=RECORD_PROJECT_STEP_SCHEMA,
        handler=record_project_step,
        description="Record or update a project progress step.",
    )
    ctx.register_tool(
        name="record_project_tool_event",
        toolset="ProjectMgr",
        schema=RECORD_PROJECT_TOOL_EVENT_SCHEMA,
        handler=record_project_tool_event,
        description="Append a VAOForce tool event to the active project's audit log.",
    )
    ctx.register_tool(
        name="close_project",
        toolset="ProjectMgr",
        schema=CLOSE_PROJECT_SCHEMA,
        handler=close_project,
        description="Close a project after user confirmation and generate the final report.",
    )
    ctx.register_tool(
        name="consolidate_project_experiences",
        toolset="ProjectMgr",
        schema=CONSOLIDATE_PROJECT_EXPERIENCES_SCHEMA,
        handler=consolidate_project_experiences,
        description="Consolidate reusable lessons from closed projects into ProjectMgr experience.",
    )
    ctx.register_tool(
        name="use_project_experience",
        toolset="ProjectMgr",
        schema=USE_PROJECT_EXPERIENCE_SCHEMA,
        handler=use_project_experience,
        description="Use ProjectMgr experience for the current task and request user feedback.",
    )
    ctx.register_tool(
        name="recall_project_experience",
        toolset="ProjectMgr",
        schema=RECALL_PROJECT_EXPERIENCE_SCHEMA,
        handler=recall_project_experience,
        description="Recall ProjectMgr experiences relevant to a query, tool, or context.",
    )
    ctx.register_tool(
        name="rate_project_experience",
        toolset="ProjectMgr",
        schema=RATE_PROJECT_EXPERIENCE_SCHEMA,
        handler=rate_project_experience,
        description="Learn whether a recalled ProjectMgr experience applied to the current scene.",
    )
    ctx.register_tool(
        name="talk_to_project_manager",
        toolset="ProjectMgr",
        schema=TALK_TO_PROJECT_MANAGER_SCHEMA,
        handler=talk_to_project_manager,
        description="Archive a user message to ProjectMgr experience for future validation.",
    )
    ctx.register_tool(
        name="speak_to_project_manager",
        toolset="ProjectMgr",
        schema=SPEAK_TO_PROJECT_MANAGER_SCHEMA,
        handler=speak_to_project_manager,
        description="Deprecated alias for talk_to_project_manager.",
    )
