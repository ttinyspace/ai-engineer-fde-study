import asyncio
import time

from fastapi import APIRouter, HTTPException

from solar_cz_ai.schemas.FurnaceDiagnoseRequest import BlockRequest

router = APIRouter(prefix="/lab/async")



@router.post("/blocking")
async def blocking(req: BlockRequest):
    print("blocking_request .....")
    time.sleep(req.delay_sec)  # noqa: ASYNC251 - intentional blocking anti-pattern for benchmark lab
    print("blocking_request .....end")

    result={
        "status": "success",
        "data": {

        },
        "code": 200
    }
    return result


@router.post("/non-blocking")
async def nonBlocking(req: BlockRequest):
    print("non_blocking .....")
    await asyncio.sleep(req.delay_sec)
    print("non_blocking .....end")
    result={
        "status": "success",
        "data": {},
        "code": 200
    }
    return result


def sync_work(delay_sec):
    print("sync_work .....")
    time.sleep(delay_sec)
    print("sync_work .....end")
    return "done"

@router.post("/threadpool")
async def threadPool(req:BlockRequest):

    if req.simulate_error:
        raise HTTPException(status_code=400, detail="Simulation error")

    result=await asyncio.to_thread(sync_work,req.delay_sec)

    return {"status": "success", "data": result, "code": 200}

