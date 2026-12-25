class A:
    def __enter__(self) -> "A":
        print("enter")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        print("exit")


if __name__ == "__main__":
    with A():
        print("同步资源管理")
