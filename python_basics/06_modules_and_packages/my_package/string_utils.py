"""String helper utilities inside `my_package`."""


def slugify(text):
    """Convert text into a lowercase hyphen-separated URL slug."""
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return "-".join(cleaned.split())
