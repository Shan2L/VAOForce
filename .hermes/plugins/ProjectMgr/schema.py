CREATE_PROJECT_SCHEMA = {
    "name": "create_project",
    "description": (
        "Create a VAOForce managed project. Each project gets a stable UUID and a "
        "user-facing project code. The project owns a workspace and progress records."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "Project goal. Required and recorded as the initial goal.",
            },
            "code": {
                "type": "string",
                "description": "Optional user-facing project code. If omitted, ProjectMgr derives one from title or generates a random code.",
            },
            "title": {"type": "string", "description": "Short project title."},
            "description": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            "workspace_root": {
                "type": "string",
                "description": "Optional host root for project workspaces.",
            },
            "metadata": {"type": "object", "additionalProperties": True},
            "allow_replace_active": {
                "type": "boolean",
                "default": False,
                "description": "Normally false. Creating a new project while another is active is rejected unless the previous project has been explicitly closed/terminated by the user.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms project creation in the UI confirmation card.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "The complete project creation summary confirmed by the user.",
            },
        },
        "required": ["goal", "confirmed", "confirmation_summary"],
    },
}


GET_PROJECT_SCHEMA = {
    "name": "get_project",
    "description": "Get a managed project by user-facing code or UUID.",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "uuid": {"type": "string"},
            "include_steps": {"type": "boolean", "default": True},
        },
        "required": [],
        "oneOf": [{"required": ["code"]}, {"required": ["uuid"]}],
    },
}


LIST_PROJECTS_SCHEMA = {
    "name": "list_projects",
    "description": "List VAOForce managed projects with their code, status, goal, and workspace.",
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["active", "closed", "all"],
                "default": "active",
            },
            "limit": {"type": "integer", "default": 50},
        },
        "required": [],
    },
}


GET_ACTIVE_PROJECT_SCHEMA = {
    "name": "get_active_project",
    "description": "Return the single currently active VAOForce project, if one exists.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}


GET_PROJECT_PROGRESS_CARD_SCHEMA = {
    "name": "get_project_progress_card",
    "description": (
        "Read the current active project's progress card before doing work inside a project. "
        "Agents should call this before using other VAOForce tools when a project is active."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}


RESTART_PROJECT_SCHEMA = {
    "name": "restart_project",
    "description": (
        "Reactivate a project that has no final project summary/report, for example after server disconnect. "
        "The tool reads the project record and restores it as the single active project."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "reason": {"type": "string"},
            "confirmed_by_user": {"type": "boolean"},
        },
        "required": ["code", "reason", "confirmed_by_user"],
    },
}


UPDATE_PROJECT_GOAL_SCHEMA = {
    "name": "update_project_goal",
    "description": (
        "Change a project goal. A non-empty reason is required and stored in the goal change history."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "User-facing project code."},
            "new_goal": {"type": "string"},
            "reason": {
                "type": "string",
                "description": "Reason for changing the project goal. Required for auditability.",
            },
        },
        "required": ["code", "new_goal", "reason"],
    },
}


CONSOLIDATE_PROJECT_EXPERIENCES_SCHEMA = {
    "name": "consolidate_project_experiences",
    "description": (
        "Review finished project records and archive reusable lessons into ProjectMgr's experience database."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "min_closed_projects": {"type": "integer", "default": 1},
            "tags": {"type": "array", "items": {"type": "string"}, "default": []},
        },
        "required": [],
    },
}


USE_PROJECT_EXPERIENCE_SCHEMA = {
    "name": "use_project_experience",
    "description": (
        "Search and use ProjectMgr experience/lessons for the current task. The frontend will ask the user "
        "to rate the used experience and update ProjectMgr XP."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            "limit": {"type": "integer", "default": 3},
        },
        "required": ["query"],
    },
}


RECALL_PROJECT_EXPERIENCE_SCHEMA = {
    "name": "recall_project_experience",
    "description": "Recall ProjectMgr experiences relevant to a user query, tool name, or current context.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "tool_name": {"type": "string"},
            "context": {"type": "string"},
            "limit": {"type": "integer", "default": 5},
        },
        "required": [],
    },
}


RATE_PROJECT_EXPERIENCE_SCHEMA = {
    "name": "rate_project_experience",
    "description": (
        "Record user feedback for a used ProjectMgr experience. Positive feedback strengthens "
        "the current trigger scene; negative feedback records a current-vs-source scene diff and "
        "downranks the experience for similar future scenes instead of deleting it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "usage_id": {"type": "string"},
            "experience_id": {"type": "string"},
            "rating": {"type": "string", "enum": ["positive", "negative"]},
            "score": {"type": "integer", "minimum": 1, "maximum": 10},
            "feedback": {
                "type": "string",
                "description": (
                    "Optional user explanation. For negative feedback, include why the recalled "
                    "experience did not apply to the current scene when available."
                ),
            },
        },
        "required": ["experience_id", "rating", "score"],
    },
}


TALK_TO_PROJECT_MANAGER_SCHEMA = {
    "name": "talk_to_project_manager",
    "description": "Archive a user message to ProjectMgr experience for later validation without closing the project.",
    "parameters": {
        "type": "object",
        "properties": {
            "message": {"type": "string"},
            "project_code": {"type": "string"},
            "context": {"type": "string"},
        },
        "required": ["message"],
    },
}


SPEAK_TO_PROJECT_MANAGER_SCHEMA = {
    **TALK_TO_PROJECT_MANAGER_SCHEMA,
    "name": "speak_to_project_manager",
    "description": "Deprecated alias for talk_to_project_manager.",
}


RECORD_PROJECT_STEP_SCHEMA = {
    "name": "record_project_step",
    "description": (
        "Create or update a project step. Use this to record model optimization work, "
        "tool outputs, artifacts, decisions, and progress under one project code."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "step_id": {
                "type": "string",
                "description": "Optional stable step id. If omitted, ProjectMgr creates one.",
            },
            "title": {"type": "string"},
            "status": {
                "type": "string",
                "enum": ["planned", "in_progress", "blocked", "completed", "cancelled"],
                "default": "planned",
            },
            "summary": {"type": "string"},
            "details": {"type": "string"},
            "artifacts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "kind": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["path"],
                },
                "default": [],
            },
            "tool_refs": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": True},
                "default": [],
            },
            "notes": {"type": "string"},
        },
        "required": ["code", "title"],
    },
}


RECORD_PROJECT_TOOL_EVENT_SCHEMA = {
    "name": "record_project_tool_event",
    "description": "Append a VAOForce tool start/complete/failed event to the active project's audit log.",
    "parameters": {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string"},
            "status": {"type": "string"},
            "event_id": {"type": "string"},
            "summary": {"type": "string"},
            "details": {"type": "object", "additionalProperties": True},
            "duration_ms": {"type": "number"},
        },
        "required": ["tool_name", "status"],
    },
}


CLOSE_PROJECT_SCHEMA = {
    "name": "close_project",
    "description": (
        "Close a project only when the user decides it is finished. The tool records "
        "whether the goal was achieved, unmet reasons, and writes a final Markdown report."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "goal_achieved": {"type": "boolean"},
            "outcome_summary": {"type": "string"},
            "unmet_reasons": {
                "type": "array",
                "items": {"type": "string"},
                "default": [],
            },
            "next_steps": {"type": "array", "items": {"type": "string"}, "default": []},
            "user_note": {
                "type": "string",
                "description": "Optional user note for this project closure.",
            },
            "message_to_project_manager": {
                "type": "string",
                "description": "Optional message from the user to ProjectMgr. This is archived into ProjectMgr experience for future validation.",
            },
            "confirmed_by_user": {
                "type": "boolean",
                "description": "Must be true only after the user explicitly decides to close the project.",
            },
        },
        "required": ["code", "goal_achieved", "outcome_summary", "confirmed_by_user"],
    },
}
