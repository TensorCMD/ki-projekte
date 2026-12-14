def iseven(n: Int) -> Bool:
    if n % 2 == 0:
        return True
    else:
        return False


def isodd(n: Int) -> Bool:
    if n % 2 != 0:
        return True
    else:
        return False


def mainterm(n: Int) -> Int:
    while n != 1:
        if iseven(n):
            n = n // 2
        else:
            n=n*3+1
    print("FAILED")
def main():
    var n=0
    var Run: Bool =True
    while Run:
        n+=1
        mainterm(n)
        if mainterm(n) != 1 : print("haha gefunden",mainterm(n))




            


