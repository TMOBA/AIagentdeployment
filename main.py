import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, field_validator

from agent import run_agent

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Note Agent")
templates = Jinja2Templates(directory="templates")


class AgentRequest(BaseModel):
    prompt: str

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Prompt cannot be empty")
        return v


class AgentResponse(BaseModel):
    response: str


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/agent", response_model=AgentResponse)
async def invoke_agent(request: AgentRequest):
    """Invoke the AI agent with a prompt."""
    try:
        result = run_agent(request.prompt)
        return AgentResponse(response=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error invoking agent: {e}")