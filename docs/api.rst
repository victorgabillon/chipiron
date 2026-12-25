Chipiron public API entrypoints
===============================

This is a curated source reference, not an automatically generated inventory of
private modules. Follow the linked definitions for signatures and docstrings.
The documentation builder does not import these modules or mock missing scientific
dependencies. Existing runtime/typing/installed-package CI validates imports and
behavior separately; a successful prose build does not replace those checks.

``chipiron.environments.morpion.bootstrap.operator_cli``
  Operator command parsing; lifecycle owns preparation and resume.
  :source:`Source <src/chipiron/environments/morpion/bootstrap/operator_cli.py>`.

``chipiron.environments.morpion.bootstrap.lifecycle``
  Fresh/resume/fork admission, not a second search engine.
  :source:`Source <src/chipiron/environments/morpion/bootstrap/lifecycle.py>`.

``chipiron.environments.morpion.learning.actor_training.train_actor_offline``
  Explicit offline actor training; no automatic live activation.
  :source:`Source <src/chipiron/environments/morpion/learning/actor_training.py>`.

``chipiron.environments.morpion.bootstrap.dashboard.app.run_dashboard_app``
  Existing five-page dashboard, optional UI dependency.
  :source:`Source <src/chipiron/environments/morpion/bootstrap/dashboard/app.py>`.
