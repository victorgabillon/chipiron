Chipiron documentation
======================

.. container:: chipiron-intro

   **Explore possible futures.**

   How does a game engine choose a move? Chipiron explores different lines of
   play and evaluates the positions it reaches. Each arm of the squid traces
   one possibility. Its eyes follow the selected move, marked in orange.

   `Play chess or checkers online <https://chipiron-759534873716.europe-west1.run.app/>`_

To see how a search can teach a model, follow two rounds of learning in
:doc:`Integer Reduction <docs/architecture/bootstrap_integer_reduction>`.
For longer Morpion Solitaire experiments, see the
:doc:`run and recovery guide <docs/morpion_run_lifecycle>`.

Use the documentation version matching your installed package. ``latest`` follows
the default branch and ``stable`` tracks a released tag. A documentation build
does not qualify a scientific runtime.

.. toctree::
   :maxdepth: 2
   :caption: Start here

   docs/getting_started
   docs/concepts

.. toctree::
   :maxdepth: 1
   :caption: Guides and contracts

   GLOSSARY
   Bootstrap operator <src/chipiron/environments/morpion/bootstrap/README>
   Architecture and ownership <docs/architecture/morpion_bootstrap_runtime_map>
   Bootstrap through Integer Reduction <docs/architecture/bootstrap_integer_reduction>
   Optional native Morpion backend <docs/architecture/native_morpion_backend>
   Native Morpion backend readiness <docs/architecture/native_morpion_backend_readiness>
   docs/morpion_run_lifecycle
   docs/research/morpion_quiescent_fork
   docs/research/selective_action_comparisons
   docs/learning/morpion_actor_data
   docs/learning/morpion_actor_training
   docs/learning/morpion_actor_interfaces
   docs/learning/morpion_actor_initialization
   docs/learning/morpion_actor_live_rollouts
   Dashboard and Record replay <docs/learning/morpion_dashboard>
   docs/testing
   docs/model_bundles
   docs/learning/torch_execution_profiles

.. toctree::
   :maxdepth: 1
   :caption: Reference and contribution

   docs/api
   docs/ecosystem
   docs/README
   docs/history
