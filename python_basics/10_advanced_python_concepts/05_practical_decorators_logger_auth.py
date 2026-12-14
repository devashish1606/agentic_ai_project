"""
╔══════════════════════════════════════════════════════════════════════════════╗
║            05. PRACTICAL DECORATORS: LOGGER & AUTHORIZATION GUARD            ║
╚══════════════════════════════════════════════════════════════════════════════╝

  REAL-WORLD DECORATOR PATTERNS:
   ├── 1. Logger Decorator        -> logs function name, args, result & errors
   └── 2. Authorization Decorator -> blocks execution unless user role matches!

  -> Full visual guide: see `10_advanced_python_concepts/THEORY.md`
"""

from functools import wraps


# ==============================================================================
# 1. LOGGER DECORATOR
# ==============================================================================
def log_calls(func):
    """Log every call's arguments and return value (or raised exception)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"  [LOG] Calling {func.__name__}(args={args}, kwargs={kwargs})")
        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            print(f"  [LOG] {func.__name__} raised {type(exc).__name__}: {exc}")
            raise
        print(f"  [LOG] {func.__name__} returned {result!r}")
        return result
    return wrapper


# ==============================================================================
# 2. AUTHORIZATION (ROLE-BASED ACCESS) DECORATOR
# ==============================================================================
def require_role(required_role):
    """Decorator factory: permits call only when `user['role'] == required_role`."""
    def decorator(func):
        @wraps(func)
        def wrapper(user, *args, **kwargs):
            role = user.get("role")
            if role != required_role:
                raise PermissionError(
                    f"Access denied for {user.get('name')!r} (role={role!r}; needs {required_role!r})"
                )
            return func(user, *args, **kwargs)
        return wrapper
    return decorator


@log_calls
def calculate_discount(price, percent):
    return price * (1 - percent / 100)


@log_calls
@require_role("admin")
def delete_database_backup(user, backup_id):
    return f"Backup #{backup_id} deleted by {user['name']}"


def main():
    print("--- 1. Logger Decorator ---")
    calculate_discount(1000, percent=15)

    print("\n--- 2. Stacked Logger + Authorization Decorator ---")
    admin_user = {"name": "Asha", "role": "admin"}
    viewer_user = {"name": "Ravi", "role": "viewer"}

    print("Admin result:", delete_database_backup(admin_user, 42))
    try:
        delete_database_backup(viewer_user, 42)
    except PermissionError as err:
        print("Blocked unauthorized user:", err)


if __name__ == "__main__":
    main()
