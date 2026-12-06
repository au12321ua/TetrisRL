"""版本化的游戏契约；无版本的历史文件始终解释为旧规则。"""

LEGACY_RULES = "legacy_visible_spawn_v1"
PROJECT_RULES = "project_rules_v2"
RULES = (LEGACY_RULES, PROJECT_RULES)
HIDDEN_ROWS = 4


def validate_rules(rules):
    if rules not in RULES:
        raise ValueError(f"rules must be one of {RULES}")
    return rules


def require_legacy(rules, component):
    validate_rules(rules)
    if rules != LEGACY_RULES:
        raise ValueError(f"{component} only supports {LEGACY_RULES}")


class Candidate(tuple):
    """保留原有元组解包接口，另带程序判定的终局标记。"""

    def __new__(cls, values, terminal=False):
        obj = super().__new__(cls, values)
        obj.terminal = bool(terminal)
        return obj
