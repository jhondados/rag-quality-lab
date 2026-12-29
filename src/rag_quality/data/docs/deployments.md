---
title: Deployments
groups: [engineering]
status: active
---

## Release window

Deploy to production from Monday to Thursday, between 09:00 and 16:00. Releases outside the window need approval from the on-call lead.

## Rollback

Roll back if the error rate stays above 2 percent for five minutes. Use the previous image and do not fix forward.

## Database changes

Database migrations must work with the previous version of the code. Ship them one release before the code that needs them.
