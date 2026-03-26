from __future__ import annotations

import json

from ai_research_agent.models.paper import DigestReport


class JSONWriter:
    def render(self, report: DigestReport) -> str:
        return json.dumps(report.to_dict(), indent=2, sort_keys=False)

