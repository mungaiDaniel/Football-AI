from pydantic import BaseModel


class UnderstatStatusOut(BaseModel):
    available: bool  # the daily check has seen JSON from the endpoint
    checked_on: str | None  # date of the last request
