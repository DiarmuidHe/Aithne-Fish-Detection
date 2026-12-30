"""Account administration: ``python -m app.manage --help``.

Passwords are prompted for, never passed as arguments, where they would end up in the
shell history and the process list.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from sqlalchemy import func, select

from app.db.database import SessionLocal
from app.db.models import User, Video
from app.services import auth


def read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    password = getpass.getpass("New password: ")
    if getpass.getpass("Repeat it: ") != password:
        raise auth.AccountError("The two passwords differ.")
    return password


def find(db, username: str) -> User:
    user = db.scalar(select(User).where(User.username == auth.normalise_username(username)))
    if user is None:
        raise auth.AccountError(f"There is no account called {username}.")
    return user


def run(args, db) -> str:
    if args.command == "list-users":
        counts = dict(db.execute(select(Video.owner_id, func.count()).group_by(Video.owner_id)).all())
        return "\n".join(
            f"{user.username}\t{user.role}\t{'active' if user.is_active else 'disabled'}\t"
            f"{'password set' if user.password_hash else 'NO PASSWORD'}\t"
            f"{counts.get(user.id, 0)} videos"
            for user in db.scalars(select(User).order_by(User.username))) or "No accounts."
    if args.command == "create-user":
        username = auth.valid_username(args.username)
        return f"Created {auth.create_user(db, username, read_password(args.password_stdin)).username}."
    user = find(db, args.username)
    if args.command == "set-password":
        auth.set_password(db, user, read_password(args.password_stdin))
        return f"Password set for {user.username}. Any open sessions were signed out."
    if args.command == "set-role":
        # Read again on every request, so open sessions need not end.
        user.role = args.role
        db.commit()
        return f"Done: {user.username} is now {user.role}."
    if args.command == "rename-user":
        new = auth.valid_username(args.new_username)
        if db.scalar(select(User.id).where(User.username == new)) is not None:
            raise auth.AccountError(f"The account {new} already exists.")
        user.username = new
    else:
        user.is_active = args.command == "enable-user"
    auth.revoke_all_sessions(db, user.id)
    db.commit()
    return f"Done: {user.username} is {'active' if user.is_active else 'disabled'}."


def main(argv=None, session_factory=SessionLocal) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.manage", description="Manage accounts.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-users")
    for name in ("create-user", "set-password"):
        command = commands.add_parser(name)
        command.add_argument("username")
        command.add_argument("--password-stdin", action="store_true",
                             help="read the password from standard input instead of prompting")
    rename = commands.add_parser("rename-user")
    rename.add_argument("username")
    rename.add_argument("new_username")
    for name in ("disable-user", "enable-user"):
        commands.add_parser(name).add_argument("username")
    role = commands.add_parser("set-role", help="developers and admins can use CVAT review")
    role.add_argument("username")
    role.add_argument("role", choices=auth.ROLES)
    args = parser.parse_args(argv)
    with session_factory() as db:
        try:
            print(run(args, db))
        except auth.AccountError as exc:
            print(exc, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
