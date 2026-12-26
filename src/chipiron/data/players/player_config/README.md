# Player configuration

The YAML files in this directory follow [`PlayerArgs`](../../../players/player_args.py)
and its nested dataclass schemas. Use those definitions when adding or changing
a player configuration.

Chess search-dynamics copy-stack optimization is configured in the script-level
`implementation_args.search_dynamics_addon`, not in player
`main_move_selector.anemone_args.search.*` blocks.
