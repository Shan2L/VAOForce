BUILD_ISA_DATABASE_SCHEMA = {
    "name": "build_isa_database",
    "description": (
        "Build SQLite instruction lookup databases from AMD ISA PDF text. "
        "The index stores source PDF path, architecture, page, line, matched token, "
        "and nearby PDF text snippet. Short plugin name: isaEnc."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pdf_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "PDF paths. Defaults to RDNA3/RDNA4 PDFs stored in the isaEncyclopedia plugin data directory.",
            },
            "output_dir": {
                "type": "string",
                "description": "Directory for generated SQLite DBs. Defaults to the isaEncyclopedia plugin data directory.",
            },
            "force_rebuild": {"type": "boolean", "default": False},
            "context_lines": {"type": "integer", "default": 8},
        },
        "required": [],
    },
}


LOOKUP_AMD_ISA_INSTRUCTION_SCHEMA = {
    "name": "lookup_amd_isa_instruction",
    "description": (
        "Look up an AMD ISA instruction or token in the indexed RDNA ISA database. "
        "Returns PDF-backed snippets with page/line references and lightweight category notes."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "instruction": {
                "type": "string",
                "description": "Instruction text such as s_waitcnt, global_load_dword, ds_read_b128, or a full ATT instruction line.",
            },
            "arch": {
                "type": "string",
                "enum": ["auto", "rdna3", "rdna4"],
                "default": "auto",
            },
            "db_path": {"type": "string", "description": "Optional SQLite DB path."},
            "limit": {"type": "integer", "default": 8},
        },
        "required": ["instruction"],
    },
}


SEARCH_AMD_ISA_SCHEMA = {
    "name": "search_amd_isa",
    "description": "Full-text-style search over indexed RDNA ISA snippets.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "arch": {
                "type": "string",
                "enum": ["auto", "rdna3", "rdna4"],
                "default": "auto",
            },
            "db_path": {"type": "string"},
            "limit": {"type": "integer", "default": 12},
        },
        "required": ["query"],
    },
}
