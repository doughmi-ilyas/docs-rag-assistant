# Git basics

Git stores the history of a project as commits. A branch is a movable pointer to a commit, so creating a branch is cheap and does not copy files.

## Branches and pull requests

Work on a feature branch and open a pull request to get a review before merging into main. Never rewrite the history of a branch other people already pulled.

## Undoing things

Use git revert to undo a published commit by creating a new commit that reverses it. Use git restore to discard uncommitted changes in a file. Use git stash to put unfinished work aside and come back to it later.
