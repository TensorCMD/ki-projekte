def main():
    var q = 1500007
    var p = 14503
    
    var n = q * p
    
    var phi = (q-1) * (p-1)

    var e = 65537
    
    var d = 2648395277
    var m = 50
    var c = pow(m, e, n)
    print(c)


