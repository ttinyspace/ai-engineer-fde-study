class TestModel:
    name: str
    concurrency: int
    time: float
    perreq: list[float]
    healthz: list[float]
    result: str
    capacity: float

    def __init__(
        self,
        name: str,
        concurrency: int,
        time: float,
        perreq: list[float],
        result: str,
        healthz: list[float],
        capacity: float,
    ) -> None:
        self.name = name
        self.concurrency = concurrency
        self.time = time
        self.perreq = perreq
        self.healthz = healthz
        self.result = result
        self.capacity = capacity

