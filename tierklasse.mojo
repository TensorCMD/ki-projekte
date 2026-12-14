struct Tier:
    var name :String
    var alter:Int

    class hund(tier):
        var rasse:String

        def __init__(inout self, name: String, alter: Int, rasse: String):
            self.name = name
            self.alter = alter
            self.rasse = rasse
    class katze(tier):
        var farbe:String

        def __init__(inout self, name: String, alter: Int, farbe: String):
            self.name = name
            self.alter = alter
            self.farbe = farbe
def main():
    var katze_mauri = Tier.katze("mauri", -1 , "braun")
    var hund_bello = Tier.hund("bello", 3, "golden retriever")
    print("katze",katze_mauri.name, katze_mauri.farbe)
    print("hund",hund_bello.name, hund_bello.rasse)