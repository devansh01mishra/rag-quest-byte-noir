"""Email ingestion for EML, MBOX, and optional MSG files."""

from __future__ import annotations

import email
import mailbox
import tempfile
from dataclasses import dataclass
from email import policy
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


@dataclass(frozen=True)
class ExtractedAttachment:
    """Raw attachment extracted from an email message for downstream ingestion."""

    filename: str
    content: bytes
    parent_source: str
    parent_message_id: str


def _extract_email_body(message: EmailMessage) -> str:
    """Extract plain-text (or fallback HTML-stripped) body from an EmailMessage."""
    if message.is_multipart():
        plain_parts: list[str] = []
        html_parts: list[str] = []
        for part in message.walk():
            disposition = str(part.get_content_disposition() or "").lower()
            if disposition == "attachment":
                continue
            ctype = part.get_content_type()
            try:
                payload = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True)
                payload = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""
            if not isinstance(payload, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(payload)
            elif ctype == "text/html":
                html_parts.append(payload)
        if plain_parts:
            return "\n\n".join(plain_parts)
        if html_parts:
            from data_ingestion.document_loader import _SafeHTMLTextExtractor

            parser = _SafeHTMLTextExtractor()
            parser.feed("\n".join(html_parts))
            parser.close()
            return parser.get_text()
        return ""

    try:
        content = message.get_content()
        return content if isinstance(content, str) else ""
    except Exception:
        raw = message.get_payload(decode=True)
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""


def _parse_single_message(
    *,
    filename: str,
    doc_id: str,
    message: EmailMessage,
    fallback_index: int,
) -> tuple[SourceRecord | None, list[ExtractedAttachment]]:
    msg_id = str(message.get("Message-ID") or f"MSG-{fallback_index:04d}").strip("<> ")
    sender = str(message.get("From") or "").strip()
    recipients = str(message.get("To") or "").strip()
    cc = str(message.get("Cc") or "").strip()
    subject = str(message.get("Subject") or "").strip()
    timestamp = str(message.get("Date") or "").strip()
    in_reply_to = str(message.get("In-Reply-To") or "").strip()
    references = str(message.get("References") or "").strip()
    thread_id = in_reply_to or (references.split()[0] if references else msg_id)

    body = normalize_text(_extract_email_body(message))
    attachments: list[ExtractedAttachment] = []
    attachment_names: list[str] = []

    for part in message.iter_attachments():
        att_name = part.get_filename()
        if not att_name:
            continue
        payload = part.get_payload(decode=True)
        if isinstance(payload, bytes) and payload:
            attachment_names.append(att_name)
            attachments.append(
                ExtractedAttachment(
                    filename=att_name,
                    content=payload,
                    parent_source=filename,
                    parent_message_id=msg_id,
                )
            )

    text_lines = [
        f"Subject: {subject}",
        f"From: {sender}",
        f"To: {recipients}",
    ]
    if cc:
        text_lines.append(f"Cc: {cc}")
    if timestamp:
        text_lines.append(f"Date: {timestamp}")
    text_lines.append(f"Message-ID: {msg_id}")
    if attachment_names:
        text_lines.append(f"Attachments: {', '.join(attachment_names)}")
    if body:
        text_lines.append("")
        text_lines.append(body)

    full_text = normalize_text("\n".join(text_lines))
    if not full_text:
        return None, attachments

    citation = f"[EMAIL: {filename} | message_id={msg_id}]"
    record = SourceRecord(
        document_id=doc_id,
        source_type="email",
        source_name=filename,
        text=full_text,
        citation=citation,
        metadata={
            "filename": filename,
            "file_type": "email",
            "message_id": msg_id,
            "email_id": msg_id,
            "thread_id": thread_id,
            "sender": sender,
            "recipients": recipients,
            "cc": cc,
            "subject": subject,
            "timestamp": timestamp,
            "attachments": attachment_names,
            "record_identity": f"email:{msg_id}",
        },
    )
    return record, attachments


def load_eml_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[ExtractedAttachment]]:
    """Parse an RFC-2822 .eml file into SourceRecords and extracted attachments."""
    msg = email.message_from_bytes(content, policy=policy.default)
    doc_id = source_id or content_hash("eml", filename)[:24]
    record, attachments = _parse_single_message(
        filename=filename,
        doc_id=doc_id,
        message=msg,  # type: ignore[arg-type]
        fallback_index=1,
    )
    return ([record] if record else []), attachments


def load_mbox_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[ExtractedAttachment]]:
    """Parse an .mbox archive containing one or more email messages."""
    doc_id = source_id or content_hash("mbox", filename)[:24]
    records: list[SourceRecord] = []
    all_attachments: list[ExtractedAttachment] = []

    with tempfile.NamedTemporaryFile(suffix=".mbox", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        mbox_obj = mailbox.mbox(str(tmp_path))
        try:
            for index, raw_msg in enumerate(mbox_obj, start=1):
                parsed = email.message_from_bytes(raw_msg.as_bytes(), policy=policy.default)
                rec, atts = _parse_single_message(
                    filename=filename,
                    doc_id=doc_id,
                    message=parsed,  # type: ignore[arg-type]
                    fallback_index=index,
                )
                if rec:
                    records.append(rec)
                all_attachments.extend(atts)
        finally:
            mbox_obj.close()
    finally:
        tmp_path.unlink(missing_ok=True)

    return records, all_attachments


def load_msg_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[ExtractedAttachment]]:
    """Parse Outlook .msg files when optional extract-msg dependency is installed."""
    try:
        import extract_msg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Outlook .msg extraction requires the optional 'extract-msg' package. "
            "Export as .eml/.mbox or install extract-msg."
        ) from exc

    doc_id = source_id or content_hash("msg", filename)[:24]
    with tempfile.NamedTemporaryFile(suffix=".msg", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        msg = extract_msg.Message(str(tmp_path))
        msg_id = str(getattr(msg, "messageId", None) or "MSG-0001").strip("<> ")
        text = normalize_text(
            "\n".join(
                [
                    f"Subject: {msg.subject or ''}",
                    f"From: {msg.sender or ''}",
                    f"To: {msg.to or ''}",
                    f"Date: {msg.date or ''}",
                    "",
                    msg.body or "",
                ]
            )
        )
        if not text:
            return [], []
        return [
            SourceRecord(
                document_id=doc_id,
                source_type="email",
                source_name=filename,
                text=text,
                citation=f"[EMAIL: {filename} | message_id={msg_id}]",
                metadata={
                    "filename": filename,
                    "file_type": "msg",
                    "message_id": msg_id,
                    "sender": msg.sender or "",
                    "recipients": msg.to or "",
                    "subject": msg.subject or "",
                    "timestamp": str(msg.date or ""),
                    "record_identity": f"email:{msg_id}",
                },
            )
        ], []
    finally:
        tmp_path.unlink(missing_ok=True)
