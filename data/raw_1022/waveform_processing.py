import os
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
import xlsxwriter
import shutil
import numpy as np
import matlab.engine
import math
import sympy
import csv

basedir = os.getcwd()
os.chdir(basedir)
eng = matlab.engine.start_matlab()
dianlucanshudir = basedir + "\circuit_parameters"
nihequxiandir = dianlucanshudir + "\fit_curves"
if os.path.exists(dianlucanshudir):
    shutil.rmtree(dianlucanshudir)
os.makedirs('circuit_parameters\fit_curves')
file_list = os.listdir(basedir)
workbook_name = basedir + "\circuit_parameters\circuit_parameters.xlsx"
workbook = xlsxwriter.Workbook(workbook_name, {'nan_inf_to_errors': True})
worksheet = workbook.add_worksheet('Circuit parameters')
worksheet.write('A1', 'No.')
worksheet.write('B1', 'ID')
worksheet.write('C1', 'Power_W')
worksheet.write('D1', 'Fitted_power_W')
worksheet.write('E1', 'Peak-to-peak_voltage_kV')
worksheet.write('F1', 'Discharge_sustaining_voltage_kV')
worksheet.write('G1', 'Breakdown_voltage_kV')
worksheet.write('H1', 'Gas-gap_capacitance_pF')
worksheet.write('I1', 'Dielectric_capacitance_pF')
worksheet.write('J1', 'Total_capacitance_pF')
worksheet.write('K1', 'Peak-to-peak_charge_nC')
worksheet.write('L1', 'Half-cycle_charge_nC')
worksheet.write('M1', 'Discharge_charge_nC')
worksheet.write('N1', 'Reduced_field_Td')

se_num = 1
row = 2

f = 8.5

for file_name in file_list:
    if os.path.splitext(file_name)[1] == '.csv':
        file_path = basedir + "\\" + file_name
        data = pd.read_csv(file_path)
        row_range = 1001     
        
        print(data.shape[1])

        if data.shape[1] == 6:
            X = data["X"].iloc[1:row_range]
            ch1 = data["CH1"].iloc[1:row_range] 
            ch2 = data["CH2"].iloc[1:row_range]
        else:
            X_value = np.arange(1000) 
            X_index = np.arange(1000)
            X = pd.Series(X_value, index=X_index)
            ch1 = data["CH1(V)"].iloc[0:row_range-1] 
            ch2 = data["CH2(V)"].iloc[0:row_range-1]
        
        float_X = X.astype(float)
        float_ch1 = ch1.astype(float)
        float_ch2 = ch2.astype(float)
        mat_X = matlab.double(float_X.values)
        mat_ch1 = matlab.double(float_ch1.values)
        mat_ch2 = matlab.double(float_ch2.values)
        
        
        def fit(x,P):
            y = P[0,0,0] + P[0,0,1]*math.cos(x*P[0,0,17]) + P[0,0,2]*math.sin(x*P[0,0,17]) + P[0,0,3]*math.cos(2*x*P[0,0,17]) + P[0,0,4]*math.sin(2*x*P[0,0,17]) + P[0,0,5]*math.cos(3*x*P[0,0,17]) + P[0,0,6]*math.sin(3*x*P[0,0,17]) + P[0,0,7]*math.cos(4*x*P[0,0,17]) + P[0,0,8]*math.sin(4*x*P[0,0,17]) + P[0,0,9]*math.cos(5*x*P[0,0,17]) + P[0,0,10]*math.sin(5*x*P[0,0,17]) + P[0,0,11]*math.cos(6*x*P[0,0,17]) + P[0,0,12]*math.sin(6*x*P[0,0,17]) + P[0,0,13]*math.cos(7*x*P[0,0,17]) + P[0,0,14]*math.sin(7*x*P[0,0,17]) + P[0,0,15]*math.cos(8*x*P[0,0,17]) + P[0,0,16]*math.sin(8*x*P[0,0,17])
            return y
        # f(x) = a0 + a1*cos(x*w) + b1*sin(x*w) + a2*cos(2*x*w) + b2*sin(2*x*w) + a3*cos(3*x*w) + b3*sin(3*x*w) + a4*cos(4*x*w) + b4*sin(4*x*w) + a5*cos(5*x*w) + b5*sin(5*x*w) + a6*cos(6*x*w) + b6*sin(6*x*w) + a7*cos(7*x*w) + b7*sin(7*x*w) + a8*cos(8*x*w) + b8*sin(8*x*w)
        

        para_1 = eng.Fourier8Fit(mat_X,mat_ch1,nargout=2)
        para_py_1 = np.array(para_1)
        ch1_fit = []
        for value in float_X.values:
            y = fit(value,para_py_1)
            ch1_fit.append(y)
            

        
       
            
        para_2 = eng.Fourier8Fit(mat_X,mat_ch2,nargout=2)
        para_py_2 = np.array(para_2)

        ch2_fit = []
        for value in float_X.values:
            y = fit(value,para_py_2)
            ch2_fit.append(y)
        
        abs_ch2_fit = []
        for i in range(len(ch2_fit)):
            abs_ch2_fit.append(abs(ch2_fit[i]))

        ch2_zero_index = abs_ch2_fit.index(min(abs_ch2_fit))
        plt.scatter(ch1_fit[ch2_zero_index] , ch2_fit[ch2_zero_index] * 0.47 * 1000 , c='b' , s = 10)



        
      
        
        
        
        
        value_ch1_sum_ch2 = []
        for i in range(len(ch1_fit)):
            value_ch1_sum_ch2.append(ch1_fit[i]+ch2_fit[i])



        
        max_index = value_ch1_sum_ch2.index(max(value_ch1_sum_ch2))
        min_index = value_ch1_sum_ch2.index(min(value_ch1_sum_ch2))

        
        ch1_fit_plt = []
        n = 0
        for value in float_X.values:
            n += 1
            if n >= 250:
                y = fit(value,para_py_1)
                ch1_fit_plt.append(y)
            if n == 750:
                break
        

        ch2_fit_plt = []
        n = 0
        for value in float_X.values:
            n += 1
            if n >= 250:
                y =  0.47 * 1000 * fit(value,para_py_2)
                ch2_fit_plt.append(y)
            if n == 750:
                break


        plt.plot(ch1_fit_plt,ch2_fit_plt, label=file_name)
        plt.scatter(ch1_fit[max_index] , ch2_fit[max_index] * 0.47 * 1000  , c='b' , s = 10)
        plt.scatter(ch1_fit[min_index] , ch2_fit[min_index] * 0.47 * 1000  , c='b' , s = 10)
        plt.legend()


        if ch1_fit[ch2_zero_index] < 0:
            


            k_tangent_line_d = (ch2_fit[ch2_zero_index] - ch2_fit[min_index]) / (ch1_fit[ch2_zero_index] - ch1_fit[min_index])
            b_tangent_line_d = ch2_fit[max_index] - k_tangent_line_d * ch1_fit[max_index]
        else:
            k_tangent_line_d = (ch2_fit[ch2_zero_index] - ch2_fit[max_index]) / (ch1_fit[ch2_zero_index] - ch1_fit[max_index])
            b_tangent_line_d = ch2_fit[max_index] - k_tangent_line_d * ch1_fit[max_index]

        tangent_line_d = []
        for i in range(len(ch1_fit)):
                tangent_line_d.append((k_tangent_line_d * ch1_fit[i] + b_tangent_line_d) * 0.47 * 1000)
        
        plt.plot(ch1_fit , tangent_line_d , c = 'b')


        k_diagonal = (ch2_fit[max_index] - ch2_fit[min_index]) / (ch1_fit[max_index] - ch1_fit[min_index])
        b_diagonal = ch2_fit[max_index] - k_diagonal * ch1_fit[max_index]
        diagonal = []
        for i in range(len(ch1_fit)):
                diagonal.append((k_diagonal * ch1_fit[i] + b_diagonal) * 0.47 * 1000)
        
        plt.plot(ch1_fit , diagonal  , c = 'g' )
     
        polygon_fit = Polygon(zip(ch1_fit, ch2_fit))
        polygon_area_fit = abs(polygon_fit.area) / 2

        x_cell = (polygon_area_fit * math.sqrt(1 + k_diagonal ** 2) / math.sqrt((ch2_fit[max_index] - ch2_fit[min_index]) ** 2 + (ch1_fit[max_index] - ch1_fit[min_index]) ** 2) + (b_tangent_line_d - b_diagonal )) / (k_diagonal - k_tangent_line_d)
        
        
        # (ch1_fit[max_index] - ch1_fit[min_index]) + (b_diagonal - b_tangent_line_d) / (k_tangent_line_d - k_diagonal)
        y_cell = k_tangent_line_d * x_cell + b_tangent_line_d


        plt.scatter(x_cell , y_cell * 0.47 * 1000  , c='fuchsia' , s = 10)

        k_tangent_line_c = (y_cell - ch2_fit[min_index]) / (x_cell - ch1_fit[min_index])
        b_tangent_line_c = ch2_fit[min_index] - k_tangent_line_c * ch1_fit[min_index]
        tangent_line_c = []
        for i in range(len(ch1_fit)):
                tangent_line_c.append((k_tangent_line_c * ch1_fit[i] + b_tangent_line_c) * 0.47 * 1000)
        
        plt.plot(ch1_fit , tangent_line_c , c = 'g' )

        # plt.scatter(float_ch1.values,float_ch2.values,s=1,c='k')
        
        
        
       
        
        C_d = k_tangent_line_d *0.47 * 1000
        C_cell = k_tangent_line_c * 0.47 *1000
        C_g = (C_d * C_cell) / (C_d - C_cell) 
        U_min = (abs(fit(para_py_2[1,0,0],para_py_1)) + abs(fit(para_py_2[1,0,1],para_py_1)) + abs(fit(para_py_2[1,0,2],para_py_1)) + abs(fit(para_py_2[1,0,3],para_py_1)))/4
        U_b = (1 / (1 + (C_g / C_d))) * U_min
        U_pp = ch1_fit[max_index] - ch1_fit[min_index]
        Q_half = 2 * 0.47 * max(abs(b_tangent_line_c),abs(ch2_fit[max_index]-k_tangent_line_c * ch1_fit[max_index])) * 1000
        Q_dis = Q_half / (1-(C_cell / C_d)) 
        Q_pp = 2 * 0.47 * max(abs(ch2_fit[max_index]),abs(ch2_fit[min_index])) * 1000
        Er = ( U_b * 1000 / (2 / 1000) ) / (101325 / ((1.380649 / (1e23)) * 473.15)) * 1e21


        









        
        
        print(file_name)
        print("U_min = %f kV" %U_min)
        print("U_b = %f kV" %U_b)
        print("U_pp = %f kV" %U_pp)
        print("C_g = %f pF" %C_g)
        print("C_d = %f pF" %C_d)
        print("C_cell = %f pF" %C_cell)
        print("Q_half = %f nC" %Q_half)
        print("Q_dis = %f nC" %Q_dis)
        print("Q_pp = %f nC" %Q_pp)
        print("Er = %f Td" %Er)

        print(abs(fit(para_py_2[1,0,0],para_py_1)))
        










        plt.rcParams['xtick.direction'] = 'in'                  
        plt.rcParams['ytick.direction'] = 'in'                  
        plt.xlabel('Voltage (kV)')                              
        plt.ylabel('Charge (nC)')                              
        fig_name = file_name.replace(".csv", "") + ".png"
        fig_path = basedir + "\\" + "circuit_parameters" + "\\" + fig_name
        
        
        polygon = Polygon(zip(ch1, ch2))
        polygon_area = abs(polygon.area)

        P = 0.47 * f * polygon_area / 2

        P_fit = 0.47 * f * polygon_area_fit
        A = "A" + str(row)
        B = "B" + str(row)
        C = "C" + str(row)
        D = "D" + str(row)
        E = "E" + str(row)
        F = "F" + str(row)
        G = "G" + str(row)
        H = "H" + str(row)
        I = "I" + str(row)
        J = "J" + str(row)
        K = "K" + str(row)
        L = "L" + str(row)
        M = "M" + str(row)
        N = "N" + str(row)








        worksheet.write(A, se_num)
        worksheet.write(B, file_name.replace(".csv", ""))
        worksheet.write(C, P)
        worksheet.write(D, P_fit)
        worksheet.write(E, U_pp)
        worksheet.write(F, U_min)
        worksheet.write(G, U_b)
        worksheet.write(H, C_g)
        worksheet.write(I, C_d)
        worksheet.write(J, C_cell)
        worksheet.write(K, Q_pp)
        worksheet.write(L, Q_half)
        worksheet.write(M, Q_dis)
        worksheet.write(N, Er)
        

        se_num = se_num + 1
        row = row + 1
        plt.savefig(fig_path, dpi=300)
        plt.show(block=False)
        plt.close()
        plt.clf()
        
        
        fitcurve_dict = {'U(kV)':ch1_fit_plt,'Q(nC)':ch2_fit_plt}
        fitcurve = pd.DataFrame(fitcurve_dict)
        fitcurve.to_csv(basedir + "\circuit_parameters\fit_curves\\" + file_name.replace(".csv", "") + "_fit.csv" , index=False)





workbook.close()



