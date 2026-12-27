#pragma once

void cuspAddFloat(const float *A, const float *B, float *C, int N);
void cuspMultiplyFloat(const float *A, const float *B, float *C, int N);
void cuspDivideFloat(const float *A, const float *B, float *C, int N);
void cuspMultiplyConstFloat(const float *A, float *C, float k, int N);
