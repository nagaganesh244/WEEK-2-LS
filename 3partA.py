def recommend_approach(scenario: dict) -> str:
    data_changes = scenario["data_changes_frequently"]
    output_format = scenario["need_specific_output_format"]
    budget = scenario["budget"]
    latency = scenario["latency_sensitive"]
    knowledge = scenario["knowledge_type"]
    # Prompt Engineering Only
    if (
        knowledge == "behavioral"
        and not data_changes
        and not output_format
        and budget == "low"
    ):
        return (
            "Prompt Engineering only: "
            "the task mainly requires instructions rather than new knowledge."
        )

    # RAG
    if (
        knowledge == "factual"
        and data_changes
    ):
        return (
            "RAG: factual information changes frequently and should be retrieved dynamically."
        )

    # Fine-Tuning
    if (
        knowledge == "behavioral"
        and output_format
        and not data_changes
    ):
        return (
            "Fine-Tuning: consistent behavior and output style matter more than external knowledge."
        )

    # RAG + Fine-Tuning
    if (
        knowledge == "both"
        or (
            knowledge == "factual"
            and output_format
        )
    ):
        return (
            "RAG + Fine-Tuning: requires up-to-date knowledge and specialized behavior."
        )

    # Latency-sensitive systems
    if latency and not data_changes:
        return (
            "Fine-Tuning: avoids retrieval overhead and improves response speed."
        )

    # Default
    return (
        "Prompt Engineering only: requirements are simple enough without extra systems."
    )

scenarios = [
    {
        "name": "Company Knowledge Base",
        "data_changes_frequently": True,
        "need_specific_output_format": False,
        "budget": "medium",
        "latency_sensitive": False,
        "knowledge_type": "factual"
    },
    {
        "name": "Customer Support Agent",
        "data_changes_frequently": False,
        "need_specific_output_format": True,
        "budget": "high",
        "latency_sensitive": True,
        "knowledge_type": "behavioral"
    },
    {
        "name": "Medical Assistant",
        "data_changes_frequently": True,
        "need_specific_output_format": True,
        "budget": "high",
        "latency_sensitive": False,
        "knowledge_type": "both"
    },
    {
        "name": "Essay Writing Helper",
        "data_changes_frequently": False,
        "need_specific_output_format": False,
        "budget": "low",
        "latency_sensitive": False,
        "knowledge_type": "behavioral"
    },
    {
        "name": "Legal Research Tool",
        "data_changes_frequently": True,
        "need_specific_output_format": True,
        "budget": "high",
        "latency_sensitive": False,
        "knowledge_type": "factual"
    }
]
print("\nRAG vs Fine-Tuning Decision Tree\n")
for scenario in scenarios:
    print("=" * 60)
    print("Scenario:", scenario["name"])
    result = recommend_approach(scenario)
    print(result)