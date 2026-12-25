import json
from datetime import datetime

from fastapi import APIRouter, Request

router = APIRouter(prefix="/test")




async def get_weather(city):
    return {"city": city, "temperature":15.0}

async def now():
    return {"now":datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


llm_tools=[
    {
        "type":"function",
        "function":{
            "name":"get_weather",
            "description":"get weather data",
            "parameters":{
                "type": "object",
                "properties":{
                    "city":{
                        "type":"string",
                        "description":"city name",
                    }
                }
                ,
                "required": ["city"],
            },

        }
    }
]

async def simple_dispatch(name:str,raw_arguments:str):

    if name=="get_weather":
        rs=await get_weather(raw_arguments)
        return  json.dumps(rs,ensure_ascii=False)

    raise ValueError(f"未知工具:{name}")


@router.get("/toolcall")
async def tool_call(request:Request,userprompt:str):
    client = request.app.state.openAI_client

    msg=[{"role":"user","content":userprompt}]
    response = await client.chat.completions.create(
        model="deepseek-v4.1-flash-1017",
        messages=msg,
        tools=llm_tools,
    )

    response_message = response.choices[0].message

    if response_message.tool_calls:

        #msg添加大模型返回的 要调用工具的描述和参数描述
        msg.append(response_message)

        tcs=response.choices[0].message.tool_calls[0]

        args=json.loads(tcs.function.arguments)
        print(args,type(args))
        fc_res=await simple_dispatch(tcs.function.name,args['city'])


        #msg添加本地调用函数返回的结果
        msg.append(
            {
                "tool_call_id":tcs.id,
                "role":"tool",
                "name":tcs.function.name,
                "content":fc_res,
            }
        )

        response = await client.chat.completions.create(
            model="deepseek-v4.1-flash-1017",
            messages=msg,
        )


    return response.choices[0].message