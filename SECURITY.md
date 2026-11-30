# Security policy

## Reporting a vulnerability

Please report a vulnerability privately through GitHub: open the repository's **Security** tab
and choose **Report a vulnerability**. Do not open a public issue for it. Include what you found,
how to reproduce it (a small PDF or request is ideal) and what an attacker could gain.

You can expect an acknowledgement within a week. A confirmed problem is fixed on the main branch
and the report is credited unless you ask otherwise.

## Scope

- The drawing reader (`src/drawing_reader/`), including its file limits: a PDF that crashes it,
  hangs it, or makes it read past its limits is in scope.
- The web service (`src/drawing_reader/app.py`): anything that stores or logs a drawing's content
  or name, serves an error from the framework, executes drawing text, or bypasses the upload size,
  queue or time budget.
- A wrong value reported as read, without its evidence or without a review flag, is a safety
  problem for the people who rely on a drawing: please report it the same way.

The hosted example site holds only synthetic and public drawings and has no accounts.

## Supported versions

Only the latest commit on the main branch is supported.
