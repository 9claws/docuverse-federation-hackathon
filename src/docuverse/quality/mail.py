import re
from email.message import EmailMessage
from email.policy import SMTP
from email.utils import formatdate, make_msgid
from pathlib import Path


class LocalMail:
    def __init__(self, directory="runtime/mail"):
        self.directory = Path(directory)
        self.outbox = self.directory / "outbox"
        self.inbox = self.directory / "inbox"

        self.outbox.mkdir(parents=True, exist_ok=True)
        self.inbox.mkdir(parents=True, exist_ok=True)

    def send_ticket(
        self,
        ticket_id,
        question,
        reason,
        employee_email,
    ):
        if not re.fullmatch(r"Q-\d{6,}", ticket_id):
            raise ValueError("Invalid ticket ID")

        message = EmailMessage(policy=SMTP)
        message["From"] = "docuverse@example.invalid"
        message["To"] = "quality@example.invalid"
        message["Cc"] = employee_email
        message["Subject"] = (
            f"[{ticket_id}] Запрос в службу качества"
        )
        message["Date"] = formatdate(localtime=False)
        message["Message-ID"] = make_msgid(
            domain="example.invalid"
        )
        message["X-DocuVerse-Ticket"] = ticket_id

        message.set_content(
            f"Обращение: {ticket_id}\n\n"
            f"Вопрос сотрудника:\n{question}\n\n"
            f"Причина эскалации: {reason}\n\n"
            "Просим предоставить подтвержденный ответ "
            "со ссылкой на нормативный документ.\n\n"
            "DocuVerse Federation"
        )

        path = self.outbox / f"{ticket_id}.eml"

        with path.open("xb") as file:
            file.write(message.as_bytes())

        return path
