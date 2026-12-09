"""Conservative guard for EXPLICIT unknown numeric requirements in Russian.

This is not a general natural-language parser. It preserves clear declarations
of uncertainty until the user supplies a value, instead of trusting an LLM's
invented zero. Ambiguous paraphrases still need model analysis and human review.
"""
import re

_UNKNOWN = re.compile(r'неизвест|не\s+(?:согласован|определ[её]н|задан|знаю|знаем|реш[её]н)|ещ[её]\s+нет', re.I)
_UNLIMITED = re.compile(r'без\s+огранич|ограничени\w*\s+нет|не\s+огранич', re.I)
_NUMBER = re.compile(r'\d+(?:[.,]\d+)?')
_FIELDS = {
    'min_mean_judge_score': (r'средн\w*\s+качеств\w*', 'Какое минимальное среднее качество требуется? Укажите долю или процент.'),
    'min_judge_coverage': (r'полнот\w*\s+провер\w*|покрыти\w*\s+провер\w*', 'Какая минимальная полнота проверки требуется?'),
    'min_judge_pass_rate': (r'дол\w*\s+зачт[её]н\w*\s+ответ\w*', 'Какая минимальная доля зачтённых ответов нужна, или такого ограничения нет?'),
    'max_generation_error_rate': (r'дол\w*[^;.!?\n]{0,40}ошиб\w*\s+генерац\w*', 'Какая доля ошибок генерации допустима?'),
    'max_judge_critical_error_rate': (r'дол\w*[^;.!?\n]{0,40}критическ\w*\s+ошиб\w*', 'Какая доля критических ошибок допустима?'),
    'min_tasks': (r'миним\w*\s+(?:(?:число|количество)\s+)?задач\w*', 'Сколько задач минимум требуется для отбора?'),
    'max_mean_solver_latency_seconds': (r'средн\w*\s+врем\w*\s+исполнител\w*', 'Какой предел среднего времени исполнителя в секундах нужен, или лимита нет?'),
    'max_mean_total_latency_seconds': (r'средн\w*\s+врем\w*\s+с\s+судь\w*', 'Какой предел среднего времени с судьёй нужен, или лимита нет?'),
    'max_mean_cost_usd': (r'средн\w*\s+стоим\w*', 'Какая максимальная средняя стоимость в USD допустима, или лимита нет?'),
    'pass_threshold': (r'порог\w*\s+зач[её]т\w*', 'Какой порог зачёта одного ответа согласован?'),
}
_NULLABLE = {'min_judge_pass_rate', 'max_mean_solver_latency_seconds',
             'max_mean_total_latency_seconds', 'max_mean_cost_usd'}


class RequirementGuard:
    def __init__(self):
        self.pending = {}

    def observe(self, text):
        # Do not split decimal fractions at their dot.
        segments = re.split(r'(?<!\d)[.!?;](?!\d)|\n', text.casefold())
        matches_any = False
        for segment in segments:
            for key, (alias, question) in _FIELDS.items():
                if key.casefold() not in segment and not re.search(alias, segment):
                    continue
                matches_any = True
                if _UNKNOWN.search(segment):
                    self.pending[key] = question
                elif _NUMBER.search(segment) or (key in _NULLABLE and _UNLIMITED.search(segment)):
                    self.pending.pop(key, None)
        # A direct numeric answer to our sole outstanding question is unambiguous.
        if not matches_any and len(self.pending) == 1 and not _UNKNOWN.search(text):
            key = next(iter(self.pending))
            if re.fullmatch(r'\s*\d+(?:[.,]\d+)?\s*%?\s*', text):
                self.pending.pop(key)
            elif key in _NULLABLE and _UNLIMITED.search(text):
                self.pending.pop(key)

    def questions(self):
        return tuple(list(self.pending.values())[:3])
