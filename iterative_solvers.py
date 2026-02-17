

import numpy as np





A_1=np.array([[3,5,3],[2,2,3]])
b_1=np.array([1,3])
A_2=np.array([[3,3,-6],[-4,7,-8],[5,7,-9]])
b_2=np.array([0,-5,3])
A_3=np.array([[4,1,1],[2,-9,0],[0,-6,-8]])
b_3=np.array([6,-7,14])
A_4=np.array([[3,0,4],[7,4,2],[-1,1,2]])
b_4=np.array([7,13,2])
A_5=np.array([[3, -1 ,0],[-1, 3 ,-1],[0, -1, 3]])
b_5=np.array([2, 1, 2])

x_0=np.zeros(3)
def JOR(A,b,x_0,ITMAX,TOL,w,OPT):
   assert np.shape(A)[0]==np.shape(A)[1], "A nu e patratica"
   assert np.shape(A)[0]==np.shape(b)[0], "A si b nu sunt compatibile"
   assert np.linalg.det(A)!=0, "A nu e inversabila"
  
   
   k=1
   n=np.shape(A)[0]
   
 
   x_1=np.zeros(n)
   x_2=np.zeros(n)
   err=0
   for i in range(0,n):
       it=A[i,:]
       
       x_1[i]=(w/A[i,i])*(b[i]-np.dot(it,x_0)+A[i,i]*x_0[i])+(1-w)*x_0[i]
   err=np.linalg.norm(np.subtract(x_1,x_0))
   print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
   if OPT==1:
    while( k<ITMAX and np.linalg.norm(b-A@x_1)>=TOL):
          for i in range(0,n):
              it=A[i,:]
              x_2[i]=(w/A[i,i])*(b[i]-np.dot(it,x_1)+A[i,i]*x_1[i])+(1-w)*x_1[i]
          err=np.linalg.norm(np.subtract(x_2,x_1))
          x_1=x_2
          k=k+1
          print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
   else:
       while( k<ITMAX and err>=TOL):
             for i in range(0,n):
                 it=A[i,:]
                 x_2[i]=(w/A[i,i])*(b[i]-np.dot(it,x_1)+A[i,i]*x_1[i])+(1-w)*x_1[i]
             err=np.linalg.norm(np.subtract(x_2,x_1))
             x_1=x_2
             k=k+1
             print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))

   return x_1,k




           
      
           
def SOR(A,b,x_0,ITMAX,TOL,w,OPT):
   assert np.linalg.det(A)!=0, "A nu e inversabila"
   assert np.shape(A)[0]==np.shape(A)[1], "A nu e patratica"
   assert np.shape(A)[0]==np.shape(b)[0], "A si b nu sunt compatibile"
  
   k=1
   n=np.shape(A)[0]
   
 
   x_1=np.zeros(n)
   x_2=np.zeros(n)
   err=0
   for i in range(0,n):
       sum1=0
       sum2=0
       for j in range(0,i):
           sum1=sum1+A[i,j]*x_1[j]
       for j in range (i+1,n):
           sum2=sum2+A[i,j]*x_0[j]
        
         
       
       x_1[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_0[i]
   err=np.linalg.norm(np.subtract(x_1,x_0))
   print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
   if OPT==1:
    while( k<ITMAX and np.linalg.norm(b-A@x_1)>=TOL):
          for i in range(0,n):
              sum1=0
              sum2=0
              for j in range(0,i):
                  sum1=sum1+A[i,j]*x_2[j]
              for j in range (i+1,n):
                  sum2=sum2+A[i,j]*x_1[j]
              x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
          err=np.linalg.norm(np.subtract(x_2,x_1))
          x_1=x_2
          k=k+1
          print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
   else:
      while( k<ITMAX and err>=TOL):
            for i in range(0,n):
                sum1=0
                sum2=0
                for j in range(0,i):
                    sum1=sum1+A[i,j]*x_2[j]
                for j in range (i+1,n):
                    sum2=sum2+A[i,j]*x_1[j]
                x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
            err=np.linalg.norm(np.subtract(x_2,x_1))
            x_1=x_2
            k=k+1
            print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
         
   return x_1,k



def SORb(A,b,x_0,ITMAX,TOL,w,OPT):
    assert np.linalg.det(A)!=0, "A nu e inversabila"
    assert np.shape(A)[0]==np.shape(A)[1], "A nu e patratica"
    assert np.shape(A)[0]==np.shape(b)[0], "A si b nu sunt compatibile"
    k=1
    n=np.shape(A)[0]
    x_1=np.zeros(n)
    x_2=np.zeros(n)
    err=0
    for i in range(0,n):
        sum1=0
        sum2=0
        for j in range(0,i):
            sum1=sum1+A[i,j]*x_0[j]
        for j in range (i+1,n):
            sum2=sum2+A[i,j]*x_1[j]
         
        x_1[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_0[i]
    err=np.linalg.norm(np.subtract(x_1,x_0))
    print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
    if OPT==1:
     while( k<ITMAX and np.linalg.norm(b-A@x_1)>=TOL):
           for i in range(0,n):
               sum1=0
               sum2=0
               for j in range(0,i):
                   sum1=sum1+A[i,j]*x_1[j]
               for j in range (i+1,n):
                   sum2=sum2+A[i,j]*x_2[j]
               x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
           err=np.linalg.norm(np.subtract(x_2,x_1))
           
           x_1=x_2
           k=k+1
           print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
    else:
        while( k<ITMAX and err>=TOL):
              for i in range(0,n):
                  sum1=0
                  sum2=0
                  for j in range(0,i):
                      sum1=sum1+A[i,j]*x_1[j]
                  for j in range (i+1,n):
                      sum2=sum2+A[i,j]*x_2[j]
                  x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
              err=np.linalg.norm(np.subtract(x_2,x_1))
              x_1=x_2
              k=k+1
              print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
        
          
    return x_1,k



def SSOR(A,b,x_0,ITMAX,TOL,w,OPT):
    assert np.linalg.det(A)!=0, "A nu e inversabila"
    assert np.shape(A)[0]==np.shape(A)[1], "A nu e patratica"
    assert np.shape(A)[0]==np.shape(b)[0], "A si b nu sunt compatibile"
    assert np.array_equal(A,np.transpose(A))==1,"A nu e simetrica"
    k=1
    n=np.shape(A)[0]
    x_1=np.zeros(n)
    x_2=np.zeros(n)
    err=0
    for i in range(0,n):
        sum1=0
        sum2=0
        for j in range(0,i):
            sum1=sum1+A[i,j]*x_1[j]
        for j in range (i+1,n):
            sum2=sum2+A[i,j]*x_0[j]
        x_1[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_0[i]
    x_0=x_1
    for i in range(0,n):
       sum1=0
       sum2=0
       for j in range(0,i):
           sum1=sum1+A[i,j]*x_1[j]
       for j in range (i+1,n):
           sum2=sum2+A[i,j]*x_2[j]
        
       x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
    err=np.linalg.norm(np.subtract(x_2,x_0))
    x_1=x_2
    print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
    if OPT==1:
     while( k<ITMAX and np.linalg.norm(b-A@x_1)>=TOL):
        for i in range(0,n):
            sum1=0
            sum2=0
            for j in range(0,i):
                sum1=sum1+A[i,j]*x_1[j]
            for j in range (i+1,n):
                sum2=sum2+A[i,j]*x_0[j]
            x_1[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_0[i]
        x_0=x_1
        for i in range(0,n):
           sum1=0
           sum2=0
           for j in range(0,i):
               sum1=sum1+A[i,j]*x_1[j]
           for j in range (i+1,n):
               sum2=sum2+A[i,j]*x_2[j]
            
           x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
        err=np.linalg.norm(np.subtract(x_2,x_0))
        
        x_1=x_2
        k=k+1
        print(k,'{:.4E}'.format(err),'{:.4E}'.format(np.linalg.norm(b-A@x_1)))
    else:
        while( k<ITMAX and err>=TOL):
           for i in range(0,n):
               sum1=0
               sum2=0
               for j in range(0,i):
                   sum1=sum1+A[i,j]*x_1[j]
               for j in range (i+1,n):
                   sum2=sum2+A[i,j]*x_0[j]
               x_1[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_0[i]
           x_0=x_1
           for i in range(0,n):
              sum1=0
              sum2=0
              for j in range(0,i):
                  sum1=sum1+A[i,j]*x_1[j]
              for j in range (i+1,n):
                  sum2=sum2+A[i,j]*x_2[j]
               
              x_2[i]=(w/A[i,i])*(b[i]-sum2-sum1)+(1-w)*x_1[i]
           err=np.linalg.norm(np.subtract(x_2,x_0))
           x_1=x_2
           k=k+1
           print(k,'{:.4e}'.format(err),'{:.4e}'.format(np.linalg.norm(b-A@x_1)))
    return x_1,k
#print(JOR(A_1,b_1,x_0,1000,1.0e-14,1,0))
#print(JOR(A_1,b_1,x_0,1000,1.0e-14,1,1))
#print(JOR(A_2,b_2,x_0,1000,1.0e-14,1,0))
#print(JOR(A_2,b_2,x_0,1000,1.0e-14,1,1))
#print(JOR(A_3,b_3,x_0,1000,1.0e-14,1,0))
#print(JOR(A_3,b_3,x_0,1000,1.0e-14,1,1))
#print(JOR(A_4,b_4,x_0,1000,1.0e-14,1,0))
#print(JOR(A_4,b_4,x_0,1000,1.0e-14,1,1))
#print(JOR(A_5,b_5,x_0,1000,1.0e-14,1,0))
#print(JOR(A_5,b_5,x_0,1000,1.0e-14,1,1))

#print(JOR(A_1,b_1,x_0,1000,1.0e-14,0.9,0))
#print(JOR(A_1,b_1,x_0,1000,1.0e-14,0.9,1))
#print(JOR(A_2,b_2,x_0,1000,1.0e-14,0.9,0))
#print(JOR(A_2,b_2,x_0,1000,1.0e-14,0.9,1))
#print(JOR(A_3,b_3,x_0,1000,1.0e-14,0.9,0))
#print(JOR(A_3,b_3,x_0,1000,1.0e-14,0.9,1))
#print(JOR(A_4,b_4,x_0,1000,1.0e-14,0.9,0))
#print(JOR(A_4,b_4,x_0,1000,1.0e-14,0.9,1))
#print(JOR(A_5,b_5,x_0,1000,1.0e-14,0.9,0))
#print(JOR(A_5,b_5,x_0,1000,1.0e-14,0.9,1))

#print(SOR(A_1,b_1,x_0,1000,1.0e-14,1,0))
#print(SOR(A_1,b_1,x_0,1000,1.0e-14,1,1))
#print(SOR(A_2,b_2,x_0,1000,1.0e-14,1,0))
#print(SOR(A_2,b_2,x_0,1000,1.0e-14,1,1))
#print(SOR(A_3,b_3,x_0,1000,1.0e-14,1,0))
#print(SOR(A_3,b_3,x_0,1000,1.0e-14,1,1))
#print(SOR(A_4,b_4,x_0,1000,1.0e-14,1,0))
#print(SOR(A_4,b_4,x_0,1000,1.0e-14,1,1))
#print(SOR(A_5,b_5,x_0,1000,1.0e-14,1,0))
#print(SOR(A_5,b_5,x_0,1000,1.0e-14,1,1))

#print(SOR(A_1,b_1,x_0,1000,1.0e-14,0.9,0))
#print(SOR(A_1,b_1,x_0,1000,1.0e-14,0.9,1))
#print(SOR(A_2,b_2,x_0,1000,1.0e-14,0.9,0))
#print(SOR(A_2,b_2,x_0,1000,1.0e-14,0.9,1))
#print(SOR(A_3,b_3,x_0,1000,1.0e-14,0.9,0))
#print(SOR(A_3,b_3,x_0,1000,1.0e-14,0.9,1))
#print(SOR(A_4,b_4,x_0,1000,1.0e-14,0.9,0))
#print(SOR(A_4,b_4,x_0,1000,1.0e-14,0.9,1))
#print(SOR(A_5,b_5,x_0,1000,1.0e-14,0.9,0))
#print(SOR(A_5,b_5,x_0,1000,1.0e-14,0.9,1))

#print(SORb(A_1,b_1,x_0,1000,1.0e-14,1,0))
#print(SORb(A_1,b_1,x_0,1000,1.0e-14,1,1))
#print(SORb(A_2,b_2,x_0,1000,1.0e-14,1,0))
#print(SORb(A_2,b_2,x_0,1000,1.0e-14,1,1))
#print(SORb(A_3,b_3,x_0,1000,1.0e-14,1,0))
#print(SORb(A_3,b_3,x_0,1000,1.0e-14,1,1))
#print(SORb(A_4,b_4,x_0,1000,1.0e-14,1,0))
#print(SORb(A_4,b_4,x_0,1000,1.0e-14,1,1))
#print(SORb(A_5,b_5,x_0,1000,1.0e-14,1,0))
#print(SORb(A_5,b_5,x_0,1000,1.0e-14,1,1))

#print(SORb(A_1,b_1,x_0,1000,1.0e-14,0.9,0))
#print(SORb(A_1,b_1,x_0,1000,1.0e-14,0.9,1))
#print(SORb(A_2,b_2,x_0,1000,1.0e-14,0.9,0))
#print(SORb(A_2,b_2,x_0,1000,1.0e-14,0.9,1))
#print(SORb(A_3,b_3,x_0,1000,1.0e-14,0.9,0))
#print(SORb(A_3,b_3,x_0,1000,1.0e-14,0.9,1))
#print(SORb(A_4,b_4,x_0,1000,1.0e-14,0.9,0))
#print(SORb(A_4,b_4,x_0,1000,1.0e-14,0.9,1))
#print(SORb(A_5,b_5,x_0,1000,1.0e-14,0.9,0))
#print(SORb(A_5,b_5,x_0,1000,1.0e-14,0.9,1))

#print(SSOR(A_1,b_1,x_0,1000,1.0e-14,1,0))
#print(SSOR(A_1,b_1,x_0,1000,1.0e-14,1,1))
#print(SSOR(A_2,b_2,x_0,1000,1.0e-14,1,0))
#print(SSOR(A_2,b_2,x_0,1000,1.0e-14,1,1))
#print(SSOR(A_3,b_3,x_0,1000,1.0e-14,1,0))
#print(SSOR(A_3,b_3,x_0,1000,1.0e-14,1,1))
#print(SSOR(A_4,b_4,x_0,1000,1.0e-14,1,0))
#print(SSOR(A_4,b_4,x_0,1000,1.0e-14,1,1))
#print(SSOR(A_5,b_5,x_0,1000,1.0e-14,1,0))
#print(SSOR(A_5,b_5,x_0,1000,1.0e-14,1,1))

#print(SSOR(A_1,b_1,x_0,1000,1.0e-14,0.9,0))
#print(SSOR(A_1,b_1,x_0,1000,1.0e-14,0.9,1))
#print(SSOR(A_2,b_2,x_0,1000,1.0e-14,0.9,0))
#print(SSOR(A_2,b_2,x_0,1000,1.0e-14,0.9,1))
#print(SSOR(A_3,b_3,x_0,1000,1.0e-14,0.9,0))
#print(SSOR(A_3,b_3,x_0,1000,1.0e-14,0.9,1))
#print(SSOR(A_4,b_4,x_0,1000,1.0e-14,0.9,0))
#print(SSOR(A_4,b_4,x_0,1000,1.0e-14,0.9,1))
#print(SSOR(A_5,b_5,x_0,1000,1.0e-14,0.9,0))
#print(SSOR(A_5,b_5,x_0,1000,1.0e-14,0.9,1))








