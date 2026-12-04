def validate_messages(messages: list[dict]) -> list[dict]:

    if not messages:
        raise ValueError("Messages cannot be empty")

    allowed_roles = {"system", "user", "assistant"}

    for index, message in enumerate(messages):

        role = message.get("role")
        content = message.get("content")

        if role not in allowed_roles:
            raise ValueError(
                f"Invalid role at message {index + 1}"
            )

        if not isinstance(content, str):
            raise ValueError(
                f"Content must be a string at message {index + 1}"
            )

        if not content.strip():
            raise ValueError(
                f"Empty content at message {index + 1}"
            )

    if not any(msg["role"] == "user" for msg in messages):
        raise ValueError("At least one user message is required")

    return messages