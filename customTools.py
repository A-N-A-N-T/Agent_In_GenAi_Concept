from langchain.tools import tool



@tool
def get_greeting(name : str) -> str:
    """"
    Generate a greeting message for a user
    """
    return f"Hello I am {name} and what about you ?"

name = input("Enter your name : ")

result = get_greeting.invoke(name)

print(result)




# Note you can also print the info. about your custom tools

print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)
