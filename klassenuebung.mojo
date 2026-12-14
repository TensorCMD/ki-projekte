struct hund:
    var name: String

    
    def __init__(inout self, name: String):

        self.name = name
def main():
    var bello = hund("bello")
    print(bello.name)

