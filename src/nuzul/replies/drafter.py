"""Modern Standard Hospitality Arabic reply drafter with Groq LLM + verified modular fallback."""

from __future__ import annotations

import os
from typing import Any

import httpx

from nuzul.data.cleaning import clean_review_text, detect_praise_signal
from nuzul.replies.verifier import verify_arabic_reply

_DEPT_CLAUSE_AR: dict[str, str] = {
    "housekeeping": "فريق الإشراف الداخلي والنظافة لمراجعة جاهزية الغرفة ومعايير العناية فوراً",
    "maintenance": "فريق الصيانة والشؤون الهندسية لفحص التجهيزات الفنية وإصلاح العطل بشكل عاجل",
    "front_desk": "إدارة المكاتب الأمامية وعلاقات النزلاء لمراجعة إجراءات الخدمة والارتقاء بتجربتكم",
    "food_beverage": "إدارة الأغذية والمشروبات والمطعم لمراجعة جودة الأصناف وسرعة التقديم",
    "facilities_it": "فريق المرافق وتقنية المعلومات لمعالجة كفاءة شبكة الإنترنت والخدمات المساندة",
    "commercial_digest": "الإدارة العليا ضمن مراجعة القيمة والتسعير وملاحظات النزلاء الكرام",
}


def build_verified_template_reply(
    guest_text: str,
    routed_slugs: list[str],
    urgency: str = "standard",
    has_praise: bool | None = None,
    allow_compensation: bool = False,
) -> str:
    """Compose a 100% policy-compliant Modern Standard Hospitality Arabic reply."""
    praise_flag = detect_praise_signal(guest_text) if has_praise is None else has_praise

    if not routed_slugs and praise_flag:
        return (
            "ضيفنا الكريم، نشكركم جزيل الشكر على كلماتكم الطيبة ومشاركتكم لتجربة إقامتكم معنا. "
            "يسعدنا كثيراً أن مستوى النظافة والخدمة قد نال استحسانكم، وسنحرص على نقل إشادتكم الكريمة "
            "إلى كافة أعضاء الفريق. نتطلع بشوق للترحيب بكم مجدداً قريباً."
        )

    if not routed_slugs:
        return (
            "ضيفنا الكريم، نشكركم على تخصيص الوقت لمشاركة تقييمكم، ونأسف بصدق لأن تجربتكم لم ترتقِ "
            "إلى تطلعاتكم. نود معرفة المزيد من التفاصيل حول الملاحظات التي واجهتكم عبر التواصل المباشر "
            "مع مكتب علاقات النزلاء ليتسنى للإدارة اتخاذ الإجراء المناسب فوراً."
        )

    opening = (
        "ضيفنا الكريم، نشكركم على إشادتكم اللطيفة بجهود فريقنا، ونعتذر منكم بصدق عما واجهتموه من ملاحظات. "
        if praise_flag
        else "ضيفنا الكريم، نشكركم على مشاركة ملاحظاتكم الصادقة، ونعتذر منكم بالغ الاعتذار عن أي إزعاج واجهتموه خلال إقامتكم. "
    )

    clauses = [_DEPT_CLAUSE_AR[s] for s in routed_slugs if s in _DEPT_CLAUSE_AR]
    if len(clauses) == 1:
        action_body = f"لقد تم توجيه ملاحظتكم مباشرة إلى {clauses[0]}."
    else:
        joined = "، وكذلك إلى ".join(clauses)
        action_body = f"لقد قمنا بتوجيه بلاغ منسق إلى {joined}."

    urgency_tail = (
        " ويتابع المدير المناوب التنفيذ الميداني حالاً لضمان راحتكم التامة."
        if urgency == "critical"
        else " ونؤكد لكم متابعة الإدارة الدقيقة لمنع تكرار ذلك وضمان أعلى معايير الضيافة."
    )

    recovery_clause = (
        " كما يسعد مدير علاقات النزلاء التواصل معكم لترتيب تعويض ضيافة مناسب يليق بكم."
        if allow_compensation
        else " ونسعد بتواصلكم المباشر مع مكتب علاقات النزلاء لأي مساعدة إضافية."
    )

    return f"{opening}{action_body}{urgency_tail}{recovery_clause}"


def draft_guarded_arabic_reply(
    guest_text: str,
    routed_slugs: list[str],
    urgency: str = "standard",
    allow_compensation: bool = False,
    prefer_llm: bool = False,
    groq_model: str = "openai/gpt-oss-120b",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Draft an empathetic Arabic reply with hard policy verification and template fallback."""
    safe_text, _ = clean_review_text(guest_text, scrub_pii=True)
    praise_flag = detect_praise_signal(safe_text)

    key = api_key or os.environ.get("GROQ_API_KEY")
    if prefer_llm and key:
        try:
            reply_llm, attempts = _generate_with_groq_and_verify(
                safe_text=safe_text,
                routed_slugs=routed_slugs,
                urgency=urgency,
                praise_flag=praise_flag,
                allow_compensation=allow_compensation,
                model=groq_model,
                api_key=key,
            )
            audit = verify_arabic_reply(
                reply_llm, routed_slugs=routed_slugs, allow_compensation=allow_compensation
            )
            if audit["passed"]:
                return {
                    "reply_ar": reply_llm,
                    "source": f"groq:{groq_model}",
                    "attempts": attempts,
                    "verification": audit,
                }
        except Exception:
            # Never block hotel operations on network/quota errors; fall through to verified template
            pass

    fallback = build_verified_template_reply(
        guest_text=safe_text,
        routed_slugs=routed_slugs,
        urgency=urgency,
        has_praise=praise_flag,
        allow_compensation=allow_compensation,
    )
    audit = verify_arabic_reply(
        fallback, routed_slugs=routed_slugs, allow_compensation=allow_compensation
    )
    return {
        "reply_ar": fallback,
        "source": "verified_modular_template",
        "attempts": 1,
        "verification": audit,
    }


def _generate_with_groq_and_verify(
    safe_text: str,
    routed_slugs: list[str],
    urgency: str,
    praise_flag: bool,
    allow_compensation: bool,
    model: str,
    api_key: str,
) -> tuple[str, int]:
    comp_rule = (
        "You may offer a courteous guest-relations hospitality gesture."
        if allow_compensation
        else "STRICT GUARDRAIL: Do NOT mention or promise any refund, discount, compensation, free night, upgrade, percentage, or currency."
    )
    dept_list = ", ".join(routed_slugs) if routed_slugs else "none (ask politely for details)"
    base_prompt = (
        "Write a concise (45-85 words) hotel management reply in warm Modern Standard Hospitality Arabic (فصحى ضيافة دافئة).\n"
        f"Active routed hotel departments that MUST be explicitly acknowledged in Arabic: {dept_list}.\n"
        f"Urgency tier: {urgency}. Praise detected in review: {praise_flag}.\n"
        f"{comp_rule}\n"
        "Output ONLY the Arabic reply paragraph, with no markdown or preamble.\n\n"
        f"Guest feedback:\n{safe_text}"
    )

    feedback_suffix = ""
    last_text = ""
    for attempt in (1, 2):
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": base_prompt + feedback_suffix}],
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            last_text = resp.json()["choices"][0]["message"]["content"].strip()

        audit = verify_arabic_reply(
            last_text, routed_slugs=routed_slugs, allow_compensation=allow_compensation
        )
        if audit["passed"]:
            return last_text, attempt
        feedback_suffix = (
            "\n\nYour previous draft violated hotel guardrails: "
            + "; ".join(audit["reasons"])
            + ". Rewrite fixing every violation."
        )

    return last_text, 2
